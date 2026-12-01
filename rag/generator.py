"""
Step 3 of the RAG pipeline: ANSWER GENERATION
---------------------------------------------
Two interchangeable answer engines:

  * ExtractiveReader - free and offline. A RoBERTa model fine-tuned on
    SQuAD 2.0 selects the exact answer span from the retrieved passages.
    It can also say "no answer" when the passages don't contain one.

  * ClaudeGenerator  - generative. Claude writes a fluent answer grounded
    ONLY in the retrieved passages and cites them as [1], [2], ...
    Needs an Anthropic API key.

  * GLMGenerator     - generative, same prompt, using Z.ai's GLM models
    (e.g. GLM-5.3-Flash). Needs a Z.ai API key.
"""

from dataclasses import dataclass

import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from .ingest import Chunk

QA_MODEL = "deepset/tinyroberta-squad2"   # ~330 MB, distilled RoBERTa, CPU-friendly
CLAUDE_MODEL = "claude-opus-5-5"


@dataclass
class Answer:
    text: str
    confidence: float | None = None     # extractive only (0-1)
    source_index: int | None = None     # which retrieved chunk the answer came from


# ---------------------------------------------------------------------------
# 1. Extractive QA (offline)
# ---------------------------------------------------------------------------
class ExtractiveReader:
    def __init__(self, model_name: str = QA_MODEL, max_answer_tokens: int = 40):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_name).eval()
        self.max_answer_tokens = max_answer_tokens

    @torch.no_grad()
    def _best_span(self, question: str, context: str) -> tuple[str, float, float]:
        """Return (answer_text, span_probability, span_logit - null_logit)."""
        enc = self.tokenizer(
            question,
            context,
            truncation="only_second",
            max_length=384,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offsets = enc.pop("offset_mapping")[0].tolist()
        seq_ids = enc.sequence_ids(0)
        out = self.model(**enc)
        start_logits, end_logits = out.start_logits[0], out.end_logits[0]
        start_probs = torch.softmax(start_logits, -1)
        end_probs = torch.softmax(end_logits, -1)

        null_logit = (start_logits[0] + end_logits[0]).item()   # [CLS] = "no answer"
        ctx = [i for i, s in enumerate(seq_ids) if s == 1]       # context tokens only
        ctx_set = set(ctx)

        best = ("", 0.0, -1e9)
        top_starts = torch.topk(start_logits[ctx], min(20, len(ctx))).indices.tolist()
        top_ends = torch.topk(end_logits[ctx], min(20, len(ctx))).indices.tolist()
        for si in top_starts:
            for ei in top_ends:
                s, e = ctx[si], ctx[ei]
                if e < s or e - s + 1 > self.max_answer_tokens or s not in ctx_set:
                    continue
                margin = (start_logits[s] + end_logits[e]).item() - null_logit
                if margin > best[2]:
                    prob = (start_probs[s] * end_probs[e]).item()
                    best = (context[offsets[s][0]: offsets[e][1]], prob, margin)
        return best

    def answer(self, question: str, results: list[tuple[Chunk, float]]) -> Answer:
        """Pick the most probable span among passages where the model prefers an
        answer over "no answer" (margin > 0). Raw logits are not comparable across
        passages, but the softmax span probability is. It is multiplied by a
        retrieval prior 1/sqrt(rank) so that, all else equal, passages the
        retriever ranked higher win (combines reader and retriever evidence)."""
        best_text, best_prob, best_score, best_idx = "", 0.0, 0.0, None
        for i, (chunk, _) in enumerate(results):
            text, prob, margin = self._best_span(question, chunk.text)
            score = prob / (i + 1) ** 0.5
            if text and margin > 0 and score > best_score:
                best_text, best_prob, best_score, best_idx = text, prob, score, i

        if best_idx is None:
            # No confident span: point the user to the top-ranked passage instead.
            return Answer(
                "No exact short answer found - see the most relevant passage below. "
                "(Tip: 'why/how' questions work better in Claude mode.)",
                0.0,
                0 if results else None,
            )
        return Answer(best_text.strip(), best_prob, best_idx)


# ---------------------------------------------------------------------------
# 2. Generative QA with Claude
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are a research assistant answering questions about academic papers.

Answer using ONLY the numbered sources provided by the user. Rules:
- Cite every claim with the source number in square brackets, e.g. [2] or [1][3].
- If the sources do not contain the answer, say so plainly instead of guessing.
- Be concise: a short paragraph, or a few bullet points for multi-part answers.
- Explain technical terms briefly when it helps a student understand."""


def format_sources(question: str, results: list[tuple[Chunk, float]]) -> str:
    """Numbered sources + question; shared by every generative engine."""
    sources = "\n\n".join(
        f"[{n}] ({chunk.source}, page {chunk.page})\n{chunk.text}"
        for n, (chunk, _) in enumerate(results, start=1)
    )
    return f"<sources>\n{sources}\n</sources>\n\nQuestion: {question}"


# ---------------------------------------------------------------------------
# 3. Generative QA with GLM (Z.ai) - OpenAI-compatible REST API
# ---------------------------------------------------------------------------
GLM_URL = "https://api.z.ai/api/paas/v4/chat/completions"
GLM_MODELS = {
    "glm-5.3-flash": "GLM-5.3-Flash (paid, low cost)",
    "glm-4.7-flash": "GLM-4.7-Flash (free tier)",
}


class GLMGenerator:
    """Calls Z.ai's chat-completions endpoint. Key: argument or ZAI_API_KEY env var."""

    def __init__(self, api_key: str | None = None, model: str = "glm-5.3-flash"):
        import os

        self.api_key = api_key or os.environ.get("ZAI_API_KEY")
        if not self.api_key:
            raise ValueError("No Z.ai API key provided.")
        self.model = model

    def answer(self, question: str, results: list[tuple[Chunk, float]]) -> Answer:
        import requests

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": format_sources(question, results)},
            ],
            # GLM "thinks" before answering; leave room for reasoning + answer.
            "max_tokens": 8192,
        }
        try:
            resp = requests.post(
                GLM_URL,
                json=payload,
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=120,
            )
        except requests.RequestException:
            return Answer("GLM error: could not connect - check your internet connection.")

        if resp.status_code == 401:
            return Answer("GLM error: the Z.ai API key is invalid.")
        if resp.status_code == 429:
            return Answer("GLM error: rate limit or quota reached - wait and try again.")
        if resp.status_code != 200:
            try:
                msg = resp.json().get("error", {}).get("message", resp.text[:200])
            except ValueError:
                msg = resp.text[:200]
            return Answer(f"GLM error ({resp.status_code}): {msg}")

        choice = resp.json()["choices"][0]
        if choice.get("finish_reason") == "sensitive":
            return Answer("GLM declined to answer this question (content filter).")
        text = (choice["message"].get("content") or "").strip()
        if choice.get("finish_reason") == "length" and not text:
            return Answer("GLM ran out of tokens while reasoning - try a shorter question.")
        return Answer(text or "(empty response)")


# ---------------------------------------------------------------------------
# 4. Conversational chatbot with GLM - streaming + multi-turn memory
# ---------------------------------------------------------------------------
CHAT_SYSTEM_PROMPT = """You are PaperChat, a friendly research assistant that helps students understand academic papers.

How to answer:
- Ground every factual claim about the paper in the numbered sources supplied with the latest question, and cite them inline like [1] or [2][3].
- If the sources do not cover the question, say so honestly. You may then add helpful general knowledge, clearly labelled as not coming from the paper.
- Write like a knowledgeable tutor: give the direct answer first, then explain. Use Markdown (short paragraphs, bullet points, **bold** key terms, tables when comparing) where it helps.
- Use the conversation history to understand follow-ups such as "explain that more simply" or "what about the second one?".
- For greetings or small talk, reply briefly and warmly, and offer to help with the paper."""

MAX_HISTORY_TURNS = 6   # earlier turns are dropped to keep requests small


def load_system_prompt() -> str:
    """Read the chatbot's system prompt from the file named by SYSTEM_PROMPT_FILE
    (default: system_prompt.txt in the project folder). Read on every request, so
    edits to the file apply immediately. Falls back to the built-in prompt."""
    import os
    from pathlib import Path

    project_dir = Path(__file__).resolve().parent.parent
    path = Path(os.environ.get("SYSTEM_PROMPT_FILE") or "system_prompt.txt")
    if not path.is_absolute():
        path = project_dir / path
    try:
        text = path.read_text(encoding="utf-8").strip()
        return text or CHAT_SYSTEM_PROMPT
    except OSError:
        return CHAT_SYSTEM_PROMPT


class _ThinkFilter:
    """Hides <think>...</think> blocks that some open-source reasoning models write
    into the answer text. Works on a stream, so tags may arrive split across chunks."""

    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self):
        self.buf, self.in_think = "", False

    @staticmethod
    def _partial_tail(text: str, tag: str) -> int:
        """Length of the longest suffix of `text` that is a prefix of `tag`."""
        for n in range(min(len(tag) - 1, len(text)), 0, -1):
            if text.endswith(tag[:n]):
                return n
        return 0

    def feed(self, chunk: str) -> tuple[str, bool]:
        """Return (visible_text, currently_thinking)."""
        self.buf += chunk
        out = ""
        while True:
            if self.in_think:
                idx = self.buf.find(self.CLOSE)
                if idx == -1:
                    keep = self._partial_tail(self.buf, self.CLOSE)
                    self.buf = self.buf[len(self.buf) - keep:] if keep else ""
                    return out, True
                self.buf, self.in_think = self.buf[idx + len(self.CLOSE):].lstrip(), False
            else:
                idx = self.buf.find(self.OPEN)
                if idx == -1:
                    keep = self._partial_tail(self.buf, self.OPEN)
                    out += self.buf[:len(self.buf) - keep]
                    self.buf = self.buf[len(self.buf) - keep:]
                    return out, False
                out += self.buf[:idx]
                self.buf, self.in_think = self.buf[idx + len(self.OPEN):], True

    def flush(self) -> str:
        rest, self.buf = ("" if self.in_think else self.buf), ""
        return rest


class OpenAICompatChat:
    """Streaming chatbot for any OpenAI-compatible /chat/completions endpoint
    (Z.ai GLM, vLLM, Ollama, ...)."""

    provider = "LLM"

    def __init__(self, base_url: str, api_key: str | None, model: str | None):
        if not api_key:
            raise ValueError(f"No {self.provider} API key provided.")
        if not model:
            raise ValueError(f"No {self.provider} model selected.")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key, self.model = api_key, model

    def _messages(self, question, results, history):
        msgs = [{"role": "system", "content": load_system_prompt()}]
        for past_q, past_a in history[-MAX_HISTORY_TURNS:]:
            msgs.append({"role": "user", "content": past_q})
            msgs.append({"role": "assistant", "content": past_a})
        msgs.append({"role": "user", "content": format_sources(question, results)})
        return msgs

    def stream(self, question: str, results: list[tuple[Chunk, float]],
               history: list[tuple[str, str]] = ()):
        """Yield ("thinking", text) | ("text", text) | ("error", message) events."""
        import json

        import requests

        payload = {
            "model": self.model,
            "messages": self._messages(question, results, list(history)),
            "max_tokens": 8192,
            "stream": True,
        }
        try:
            resp = requests.post(self.url, json=payload, stream=True, timeout=180,
                                 headers={"Authorization": f"Bearer {self.api_key}"})
        except requests.RequestException:
            yield "error", f"Could not connect to {self.provider} - check your network/VPN."
            return

        with resp:
            if resp.status_code != 200:
                yield "error", _http_error(self.provider, resp)
                return
            resp.encoding = "utf-8"
            think = _ThinkFilter()
            # Server-Sent Events: lines of `data: {json}`, ending with `data: [DONE]`.
            for line in resp.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    choice = json.loads(data)["choices"][0]
                except (ValueError, KeyError, IndexError, TypeError):
                    continue
                delta = choice.get("delta") or {}
                reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                if reasoning:
                    yield "thinking", reasoning
                if delta.get("content"):
                    visible, thinking = think.feed(delta["content"])
                    if visible:
                        yield "text", visible
                    elif thinking:
                        yield "thinking", ""
                if choice.get("finish_reason") in ("sensitive", "content_filter"):
                    yield "error", f"{self.provider} stopped this answer (content filter)."
                elif choice.get("finish_reason") == "length":
                    yield "error", "The answer was cut off (token limit reached)."
            if rest := think.flush():
                yield "text", rest


class GLMChat(OpenAICompatChat):
    """Z.ai GLM. Key: argument or ZAI_API_KEY. Model: argument, GLM_MODEL or glm-5.3-flash."""

    provider = "Z.ai"

    def __init__(self, api_key: str | None = None, model: str | None = None):
        import os

        super().__init__(GLM_URL.rsplit("/chat/completions", 1)[0],
                         api_key or os.environ.get("ZAI_API_KEY"),
                         model or os.environ.get("GLM_MODEL") or "glm-5.3-flash")


def _http_error(provider: str, resp) -> str:
    try:
        msg = resp.json().get("error", {}).get("message", "")
    except (ValueError, AttributeError):
        msg = resp.text[:200]
    if resp.status_code == 401:
        return f"The {provider} API key was rejected - check it in your .env file. ({msg})"
    if resp.status_code == 429:
        return f"{provider} rate limit or quota reached - wait a moment and try again."
    return f"{provider} error ({resp.status_code}): {msg}"


class ClaudeGenerator:
    def __init__(self, api_key: str | None = None):
        import anthropic  # imported lazily so offline mode doesn't need it

        self.anthropic = anthropic
        # With no explicit key the SDK reads ANTHROPIC_API_KEY from the environment.
        self.client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()

    def answer(self, question: str, results: list[tuple[Chunk, float]]) -> Answer:
        user_msg = format_sources(question, results)

        a = self.anthropic
        try:
            response = self.client.beta.messages.create(
                model=CLAUDE_MODEL,
                max_tokens=16000,
                system=load_system_prompt(),
                messages=[{"role": "user", "content": user_msg}],
                # If a safety classifier declines, let the API retry on a suitable model.
                betas=["server-side-fallback-2026-07-01"],
                extra_body={"fallbacks": "default"},
            )
        except a.AuthenticationError:
            return Answer("Claude error: the API key is invalid.")
        except a.RateLimitError:
            return Answer("Claude error: rate limit reached - wait a moment and try again.")
        except a.APIStatusError as e:
            return Answer(f"Claude error ({e.status_code}): {e.message}")
        except a.APIConnectionError:
            return Answer("Claude error: could not connect - check your internet connection.")

        if response.stop_reason == "refusal":
            return Answer("Claude declined to answer this question.")
        text = "".join(b.text for b in response.content if b.type == "text").strip()
        return Answer(text or "(empty response)")
