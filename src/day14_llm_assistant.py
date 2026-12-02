"""Day 14: LLM review summarisation and a support chatbot for RetailMind.

First RetailMind assistant module. It provides:
  * a map-reduce review summarisation pipeline (many reviews -> theme summary),
  * a thin, swappable LLM client (Anthropic, OpenAI, a local Hugging Face
    Transformers model, or an offline mock for testing without any key),
  * a support chatbot that keeps conversation history and answers only from
    product and policy text,
  * prompt templates that keep answers on-brand and grounded.

API keys are read from environment variables and are never hard-coded.
The heavy libraries (anthropic, openai, transformers, torch) are imported only
when that provider is used, so this module imports with no extra packages.

The product catalog and store policies below are ILLUSTRATIVE SAMPLE DATA for
a fictional store. amazon_polarity has no product IDs, so reviews are assigned
to catalog products by keyword (a stand-in for real product IDs).
"""
from pathlib import Path
import json
import os
import re
from collections import Counter

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
REPORT_DIR = ROOT / "reports"

SEED = 42
DEFAULT_ANTHROPIC_MODEL = "claude-haiku-5-5"   # override with env ANTHROPIC_MODEL
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"           # override with env OPENAI_MODEL
DEFAULT_LOCAL_MODEL = "google/flan-t5-base"    # override with env LOCAL_LLM_MODEL


# ---------------------------------------------------------------- sample catalog
PRODUCT_CATALOG = [
    {
        "id": "sw-100", "name": "SoundWave Pro Wireless Headphones", "category": "Headphones",
        "description": "Over-ear Bluetooth headphones with active noise cancellation and a 30-hour battery.",
        "features": ["Active noise cancellation", "30-hour battery life", "Bluetooth 5.3", "Foldable design"],
        "price_usd": 89.99, "warranty_months": 12,
        "keywords": ["headphone", "headphones", "earbuds", "earphones", "headset"],
        "visual": "matte black over-ear wireless headphones",
    },
    {
        "id": "pt-200", "name": "PageTurner E-Reader", "category": "E-readers",
        "description": "6.8-inch glare-free e-ink e-reader with an adjustable warm light and weeks of battery life.",
        "features": ["Glare-free e-ink screen", "Adjustable warm light", "Weeks of battery life", "Waterproof (IPX8)"],
        "price_usd": 129.99, "warranty_months": 12,
        "keywords": ["kindle", "e-reader", "ereader", "e-book", "ebook"],
        "visual": "slim e-ink e-reader with a blank screen",
    },
    {
        "id": "cm-300", "name": "ChargeMate 20K Power Bank", "category": "Chargers and batteries",
        "description": "20,000 mAh portable charger with fast USB-C charging for phones and tablets.",
        "features": ["20,000 mAh capacity", "USB-C fast charging", "Charges 3 devices at once", "LED battery indicator"],
        "price_usd": 39.99, "warranty_months": 18,
        "keywords": ["charger", "power bank", "charging cable", "usb cable"],
        "visual": "compact white portable power bank with a USB-C cable",
    },
    {
        "id": "hb-400", "name": "HomeBrew 12-Cup Coffee Maker", "category": "Kitchen appliances",
        "description": "Programmable 12-cup drip coffee maker with a built-in grinder and auto shut-off.",
        "features": ["24-hour programmable timer", "Built-in burr grinder", "Reusable filter", "Auto shut-off"],
        "price_usd": 99.99, "warranty_months": 24,
        "keywords": ["coffee maker", "coffeemaker", "coffee pot", "espresso", "drip coffee"],
        "visual": "stainless steel drip coffee maker with a glass carafe",
    },
    {
        "id": "sv-500", "name": "SnapView Compact Digital Camera", "category": "Cameras",
        "description": "20-megapixel pocket camera with 5x optical zoom and 4K video.",
        "features": ["20 MP sensor", "5x optical zoom", "4K video", "Wi-Fi photo transfer"],
        "price_usd": 249.99, "warranty_months": 12,
        "keywords": ["camera", "cameras", "lens", "megapixel"],
        "visual": "compact silver digital camera",
    },
]

STORE_POLICIES = {
    "Returns": "Items can be returned within 30 days of delivery in original condition. Return shipping is free for defective items. Refunds are issued to the original payment method within 5-7 business days after we receive the item.",
    "Shipping": "Standard shipping takes 3-5 business days. Orders over $50 ship free. Express shipping (1-2 business days) costs $12.99. Tracking details are emailed once an order ships.",
    "Warranty": "Every product has a limited warranty against manufacturing defects. The warranty length is listed on each product. It does not cover accidental damage or water damage unless the product is rated for it.",
    "Payments": "We accept major credit and debit cards and digital wallets. Charges are made when an order ships.",
    "Support hours": "The RetailMind assistant is available 24/7. Human agents are available Monday to Friday, 9am to 6pm, and can be reached by asking the assistant to connect you.",
}

# A few built-in reviews so the notebook runs even before the Day 12 dataset
# CSV is available. Real runs use the amazon_polarity reviews instead.
_DEMO_REVIEWS = [
    (1, "Great headphones, the noise cancelling is superb and the battery lasts for days."),
    (1, "Love these headphones. Very comfortable and the sound quality is excellent."),
    (0, "The headphones stopped charging after two months and support was slow to reply."),
    (0, "Headphones are uncomfortable after an hour and the bluetooth keeps dropping."),
    (1, "My new kindle is wonderful, the screen is easy on the eyes and the battery lasts weeks."),
    (1, "Best e-reader I have owned. Light, crisp screen and great for reading in bed."),
    (0, "The e-reader froze several times and the page turns are slow."),
    (0, "Ebook downloads are clunky and the screen ghosting is annoying."),
    (1, "This charger is fast and charges my phone and tablet at the same time."),
    (1, "Great power bank, small and the charger indicator light is handy."),
    (0, "The charger got very hot and stopped working within a month."),
    (0, "Charger cable feels flimsy and the power bank only holds half the advertised charge."),
    (1, "Makes a fantastic cup, this coffee maker is easy to program and clean."),
    (1, "Love waking up to fresh coffee. The coffee maker grinder works perfectly."),
    (0, "The coffee maker leaks water from the base and the coffee tastes burnt."),
    (0, "Coffee maker is loud and the carafe drips every time I pour."),
    (1, "The camera takes sharp photos and the zoom lens is impressive for the size."),
    (1, "Easy to use camera with beautiful video quality. Very happy."),
    (0, "The camera battery drains quickly and the lens cover jammed."),
    (0, "Photos are blurry in low light and the camera menu is confusing."),
]


# ---------------------------------------------------------------- prompt templates
PROMPTS = {
    "summary_system": (
        "You are RetailMind's review analyst. Summarise customer reviews into clear themes for the "
        "product team. Use only the reviews provided, stay neutral and concise, and do not invent details."
    ),
    "summary_user": (
        "Product: {name} ({category})\n"
        "Reviews in this batch: {n} ({n_pos} positive, {n_neg} negative)\n\n"
        "REVIEWS:\n{reviews}\n\n"
        "Write a theme summary with exactly these sections:\n"
        "Positive themes: (2-4 short bullet points)\n"
        "Negative themes: (2-4 short bullet points, or \"None mentioned\")\n"
        "Suggested action: (one sentence for the product team)\n"
        "Use only information from the reviews above."
    ),
    "combine_user": (
        "Product: {name} ({category})\n"
        "Below are theme summaries written for different batches of reviews ({n_reviews} reviews in total).\n\n"
        "BATCH SUMMARIES:\n{summaries}\n\n"
        "Merge them into one final summary with the same three sections: Positive themes, Negative themes, "
        "Suggested action. Remove duplicates and keep it under 150 words."
    ),
    "chat_system": (
        "You are RetailMind's customer support assistant. Brand voice: friendly, concise and professional. "
        "Answer ONLY using the CONTEXT in the latest message (product details and store policies). "
        "If the answer is not in the CONTEXT, say you don't have that information and offer to connect the "
        "customer with a human agent. Never invent prices, dates or policies. Keep answers under 80 words."
    ),
    "chat_user": "CONTEXT:\n{context}\n\nQUESTION: {question}",
}


# ---------------------------------------------------------------- LLM clients
class LLMClient:
    """Thin client interface: one method, so providers can be swapped freely."""
    name = "base"

    def complete(self, system, messages, max_tokens=600, temperature=None):
        """messages: list of {"role": "user"|"assistant", "content": str}, starting with a user turn."""
        raise NotImplementedError

    def __repr__(self):
        model = getattr(self, "model", None)
        return f"{self.__class__.__name__}(name={self.name!r}" + (f", model={model!r})" if model else ")")


class AnthropicClient(LLMClient):
    name = "anthropic"

    def __init__(self, model=None, api_key=None):
        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set. Set it as an environment variable (never in code).")
        try:
            import anthropic
        except ImportError as exc:
            raise ImportError("Install the Anthropic SDK first: pip install anthropic") from exc
        self._client = anthropic.Anthropic(api_key=key)
        self.model = model or os.environ.get("ANTHROPIC_MODEL", DEFAULT_ANTHROPIC_MODEL)

    def complete(self, system, messages, max_tokens=600, temperature=None):
        kwargs = dict(model=self.model, max_tokens=max_tokens, system=system, messages=messages)
        if temperature is not None:
            kwargs["temperature"] = temperature
        response = self._client.messages.create(**kwargs)
        return "".join(b.text for b in response.content if getattr(b, "type", "") == "text").strip()


class OpenAIClient(LLMClient):
    name = "openai"

    def __init__(self, model=None, api_key=None):
        key = api_key or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY is not set. Set it as an environment variable (never in code).")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("Install the OpenAI SDK first: pip install openai") from exc
        self._client = OpenAI(api_key=key)
        self.model = model or os.environ.get("OPENAI_MODEL", DEFAULT_OPENAI_MODEL)

    def complete(self, system, messages, max_tokens=600, temperature=None):
        kwargs = dict(model=self.model, max_completion_tokens=max_tokens,
                      messages=[{"role": "system", "content": system}] + list(messages))
        if temperature is not None:
            kwargs["temperature"] = temperature
        response = self._client.chat.completions.create(**kwargs)
        return (response.choices[0].message.content or "").strip()


class LocalTransformersClient(LLMClient):
    """Free, key-less option: a small instruction-tuned seq2seq model via Hugging Face Transformers.

    Needs `pip install transformers torch` and a one-off model download (about 1 GB
    for flan-t5-base). Quality is well below a hosted LLM, but it is a real model.
    """
    name = "local"

    def __init__(self, model=None):
        self.model = model or os.environ.get("LOCAL_LLM_MODEL", DEFAULT_LOCAL_MODEL)
        self._tokenizer = None
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            except ImportError as exc:
                raise ImportError("Install the local model libraries first: pip install transformers torch") from exc
            self._tokenizer = AutoTokenizer.from_pretrained(self.model)
            self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model)
            self._model.eval()

    def complete(self, system, messages, max_tokens=600, temperature=None):
        self._load()
        history = "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in messages[:-1])
        prompt = f"{system}\n\n{history}\n\n{messages[-1]['content']}".strip()
        inputs = self._tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
        output = self._model.generate(**inputs, max_new_tokens=min(int(max_tokens), 256), do_sample=False)
        return self._tokenizer.decode(output[0], skip_special_tokens=True).strip()


_MOCK_STOP = set("""a an the is are was were be been to of in on for and or it its this that with at by from as
i you my your me we our they them their have has had not very so but too just can will would one get got
product products review reviews""".split())


def _stem(word):
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


def _content_words(text):
    return [_stem(w) for w in re.findall(r"[a-z]+", text.lower()) if w not in _MOCK_STOP and len(w) > 2]


class MockClient(LLMClient):
    """Offline stand-in used to test the pipeline without any key or model.

    It is NOT an LLM. Summaries are frequent-word lists and chat answers are the
    best-matching lines of the supplied CONTEXT, so the pipeline, prompts and
    chatbot plumbing can be checked end to end before a real model is connected.
    """
    name = "mock"
    model = "offline-mock"

    def complete(self, system, messages, max_tokens=600, temperature=None):
        user = messages[-1]["content"]
        if "CONTEXT:" in user and "QUESTION:" in user:
            return self._answer(user)
        if "BATCH SUMMARIES:" in user:
            return self._combine(user)
        return self._summarise(user)

    @staticmethod
    def _answer(user):
        context = user.split("CONTEXT:", 1)[1].split("QUESTION:", 1)[0]
        question = user.split("QUESTION:", 1)[1]
        q_words = set(_content_words(question))
        scored = []
        for line in [l.strip() for l in context.splitlines() if l.strip()]:
            scored.append((len(q_words & set(_content_words(line))), line))
        scored.sort(key=lambda x: -x[0])
        best = [line for score, line in scored[:2] if score > 0]
        if not best:
            return ("[mock] I don't have that information, but I can connect you with a human agent "
                    "(Monday to Friday, 9am to 6pm).")
        return "[mock] Here is what I found: " + " ".join(best)

    @staticmethod
    def _themes(lines, k=4):
        counts = Counter(w for line in lines for w in _content_words(line))
        return [w for w, _ in counts.most_common(k)]

    def _summarise(self, user):
        reviews = user.split("REVIEWS:", 1)[-1].split("Write a theme summary", 1)[0]
        pos = [l.split("]", 1)[-1] for l in reviews.splitlines() if l.startswith("- [positive]")]
        neg = [l.split("]", 1)[-1] for l in reviews.splitlines() if l.startswith("- [negative]")]
        return ("Positive themes: " + (", ".join(self._themes(pos)) or "None mentioned") + "\n"
                "Negative themes: " + (", ".join(self._themes(neg)) or "None mentioned") + "\n"
                "Suggested action: Review the negative themes above first. (offline mock summary, not an LLM)")

    def _combine(self, user):
        body = user.split("BATCH SUMMARIES:", 1)[1].split("Merge them", 1)[0]
        out = {}
        for key in ("Positive themes", "Negative themes"):
            words = []
            for line in body.splitlines():
                if line.startswith(key + ":"):
                    words += [w.strip() for w in line.split(":", 1)[1].split(",") if w.strip()]
            out[key] = ", ".join(list(dict.fromkeys(words))[:5]) or "None mentioned"
        return (f"Positive themes: {out['Positive themes']}\nNegative themes: {out['Negative themes']}\n"
                "Suggested action: Review the negative themes above first. (offline mock summary, not an LLM)")


def get_client(provider=None, **kwargs):
    """Return an LLM client.

    provider: "anthropic", "openai", "local", "mock", or None to auto-detect from
    the LLM_PROVIDER / ANTHROPIC_API_KEY / OPENAI_API_KEY environment variables.
    With no key and no provider, the offline mock is used and a notice is printed.
    """
    provider = (provider or os.environ.get("LLM_PROVIDER") or "").lower() or None
    if provider is None:
        if os.environ.get("ANTHROPIC_API_KEY"):
            provider = "anthropic"
        elif os.environ.get("OPENAI_API_KEY"):
            provider = "openai"
        else:
            provider = "mock"
            print("No API key found: using the offline MockClient (pipeline test only, not an LLM). "
                  "Set ANTHROPIC_API_KEY or OPENAI_API_KEY, or use provider='local'.")
    clients = {"anthropic": AnthropicClient, "openai": OpenAIClient,
               "local": LocalTransformersClient, "mock": MockClient}
    if provider not in clients:
        raise ValueError(f"Unknown provider {provider!r}. Choose from {sorted(clients)}.")
    return clients[provider](**kwargs)


# ---------------------------------------------------------------- reviews -> products
def load_review_sample(sample_size=100_000):
    """Load reviews for summarisation.

    Uses the Day 12 amazon_polarity CSV when available; otherwise falls back to a
    small built-in demo set. Returns (DataFrame[label, text], source description).
    """
    try:
        from .day12_review_sentiment import load_reviews
        return load_reviews(sample_size=sample_size)[["label", "text"]], "amazon_polarity (Day 12 CSV)"
    except Exception as exc:  # missing CSV, missing nltk, etc.
        print(f"Using built-in demo reviews instead of the Day 12 dataset ({type(exc).__name__}).")
        demo = pd.DataFrame(_DEMO_REVIEWS, columns=["label", "text"])
        return demo, "built-in demo reviews"


def _balanced_sample(sub, n, seed):
    parts = [g.sample(n=min(len(g), n // 2), random_state=seed) for _, g in sub.groupby("label")]
    return pd.concat(parts).sample(frac=1.0, random_state=seed)


def assign_reviews_to_products(reviews, catalog=None, max_per_product=60, seed=SEED):
    """Assign reviews to catalog products by keyword match (first match wins).

    amazon_polarity has no product IDs, so this keyword rule stands in for them.
    Returns {product_id: DataFrame[label, text]} with a class-balanced sample.
    """
    catalog = PRODUCT_CATALOG if catalog is None else catalog
    text = reviews["text"].str.lower()
    remaining = pd.Series(True, index=reviews.index)
    grouped = {}
    for product in catalog:
        pattern = "|".join(re.escape(k) for k in product["keywords"])
        mask = remaining & text.str.contains(pattern, regex=True)
        sub = reviews[mask]
        if len(sub) > max_per_product:
            sub = _balanced_sample(sub, max_per_product, seed)
        grouped[product["id"]] = sub.reset_index(drop=True)
        remaining &= ~mask
    return grouped


# ---------------------------------------------------------------- summarisation pipeline
def format_reviews(df, max_chars=280):
    lines = []
    for label, text in zip(df["label"], df["text"]):
        tag = "positive" if int(label) == 1 else "negative"
        lines.append(f"- [{tag}] {' '.join(str(text).split())[:max_chars]}")
    return "\n".join(lines)


def summarize_product(client, product, reviews, batch_size=15, max_tokens=500):
    """Map-reduce summary of many reviews: summarise batches, then merge the batch summaries.

    Batching keeps every prompt short, which controls cost and works with small
    context windows, then one merge call produces the final theme summary.
    """
    n_total = len(reviews)
    result = {"product_id": product["id"], "product_name": product["name"],
              "n_reviews": n_total, "n_positive": int((reviews["label"] == 1).sum()) if n_total else 0,
              "n_negative": int((reviews["label"] == 0).sum()) if n_total else 0,
              "provider": client.name, "n_batches": 0, "summary": ""}
    if n_total == 0:
        result["summary"] = "No reviews were found for this product."
        return result

    batch_summaries = []
    for start in range(0, n_total, batch_size):
        batch = reviews.iloc[start:start + batch_size]
        prompt = PROMPTS["summary_user"].format(
            name=product["name"], category=product["category"], n=len(batch),
            n_pos=int((batch["label"] == 1).sum()), n_neg=int((batch["label"] == 0).sum()),
            reviews=format_reviews(batch))
        batch_summaries.append(client.complete(
            PROMPTS["summary_system"], [{"role": "user", "content": prompt}], max_tokens=max_tokens))
    result["n_batches"] = len(batch_summaries)

    if len(batch_summaries) == 1:
        result["summary"] = batch_summaries[0]
    else:
        joined = "\n\n".join(f"Batch {i + 1}:\n{s}" for i, s in enumerate(batch_summaries))
        prompt = PROMPTS["combine_user"].format(
            name=product["name"], category=product["category"], n_reviews=n_total, summaries=joined)
        result["summary"] = client.complete(
            PROMPTS["summary_system"], [{"role": "user", "content": prompt}], max_tokens=max_tokens)
    return result


# ---------------------------------------------------------------- support chatbot
_RETRIEVAL_STOP = set("""a an the is are was were be to of in on for and or it its this that with at by from as can
do does did how what when where which who i you my your me we our about any please tell much many""".split())


def _tokens(text):
    return {_stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _RETRIEVAL_STOP and len(w) > 1}


def build_documents(catalog=None, policies=None):
    """Turn catalog entries and store policies into retrievable text documents."""
    catalog = PRODUCT_CATALOG if catalog is None else catalog
    policies = STORE_POLICIES if policies is None else policies
    docs = []
    for p in catalog:
        text = (f"{p['name']} ({p['category']}). {p['description']} Features: {', '.join(p['features'])}. "
                f"Price: ${p['price_usd']:.2f}. Warranty: {p['warranty_months']} months.")
        docs.append({"title": p["name"], "text": text})
    for title, text in policies.items():
        docs.append({"title": f"{title} policy", "text": f"{title}: {text}"})
    return docs


def retrieve_context(query, docs, k=3):
    """Pick the k documents whose words overlap most with the query (title matches count double)."""
    q = _tokens(query)
    scored = []
    for doc in docs:
        score = len(q & _tokens(doc["text"])) + 2 * len(q & _tokens(doc["title"]))
        if score > 0:
            scored.append((score, doc))
    scored.sort(key=lambda x: -x[0])
    return [doc for _, doc in scored[:k]]


class SupportChatbot:
    """Support chatbot that keeps conversation history and answers from product/policy text."""

    def __init__(self, client, catalog=None, policies=None, max_history_turns=6, top_k=3):
        self.client = client
        self.docs = build_documents(catalog, policies)
        self.max_history_turns = max_history_turns
        self.top_k = top_k
        self.history = []      # alternating user / assistant messages (questions and answers only)
        self.transcript = []

    def reset(self):
        self.history, self.transcript = [], []

    def ask(self, question):
        last_user = next((m["content"] for m in reversed(self.history) if m["role"] == "user"), "")
        # The previous question is added to the retrieval query so follow-ups still find the right documents.
        found = retrieve_context(f"{last_user} {question}", self.docs, self.top_k)
        context = "\n".join(f"- {d['text']}" for d in found) or "No matching product or policy information found."
        user_message = {"role": "user", "content": PROMPTS["chat_user"].format(context=context, question=question)}

        recent = self.history[-2 * self.max_history_turns:]
        answer = self.client.complete(PROMPTS["chat_system"], recent + [user_message], max_tokens=300)

        self.history += [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
        self.transcript.append({"question": question, "answer": answer, "sources": [d["title"] for d in found]})
        return answer


# ---------------------------------------------------------------- assistant module
class AssistantModule:
    """First RetailMind assistant module: review theme summaries plus a support chatbot."""

    def __init__(self, client=None, reviews=None, catalog=None, policies=None,
                 summaries=None, chatbot=None):
        self.client = client or get_client()
        self.catalog = PRODUCT_CATALOG if catalog is None else catalog
        self.policies = STORE_POLICIES if policies is None else policies
        self.reviews_by_product = assign_reviews_to_products(reviews, self.catalog) if reviews is not None else {}
        self.summaries = dict(summaries or {})
        self.chatbot = chatbot or SupportChatbot(self.client, self.catalog, self.policies)

    def _product(self, product_id):
        for p in self.catalog:
            if p["id"] == product_id:
                return p
        raise KeyError(f"Unknown product id {product_id!r}.")

    def summarize(self, product_id, batch_size=15):
        result = summarize_product(self.client, self._product(product_id),
                                   self.reviews_by_product.get(product_id, pd.DataFrame(columns=["label", "text"])),
                                   batch_size=batch_size)
        self.summaries[product_id] = result
        return result

    def summarize_all(self, batch_size=15):
        return {p["id"]: self.summarize(p["id"], batch_size) for p in self.catalog}

    def chat(self, question):
        return self.chatbot.ask(question)

    def reset_chat(self):
        self.chatbot.reset()

    def save(self, report_dir=REPORT_DIR):
        return save_day14_outputs(self.summaries, self.chatbot.transcript, self.client,
                                  self.catalog, report_dir=report_dir)


# ---------------------------------------------------------------- persistence
def save_day14_outputs(summaries, transcript, client, catalog=None, source=None,
                       report_dir=REPORT_DIR):
    """Save summaries, the chat transcript, the prompt templates and the sample catalog."""
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    catalog = PRODUCT_CATALOG if catalog is None else catalog
    (report_dir / "day14_review_summaries.json").write_text(json.dumps(summaries, indent=4))
    (report_dir / "day14_chat_transcript.json").write_text(json.dumps(transcript, indent=4))
    (report_dir / "day14_prompt_templates.json").write_text(json.dumps(PROMPTS, indent=4))
    (report_dir / "day14_product_catalog.json").write_text(
        json.dumps({"products": catalog, "policies": STORE_POLICIES}, indent=4))
    meta = {"provider": client.name, "model": getattr(client, "model", None), "review_source": source}
    (report_dir / "day14_run_metadata.json").write_text(json.dumps(meta, indent=4))
    return report_dir / "day14_review_summaries.json"
