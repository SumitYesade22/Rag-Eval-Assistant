import json
from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import ToxicityMetric
from deepeval.evaluate import CacheConfig, AsyncConfig

from src.rag_pipeline import RagPipeline

load_dotenv()

GOLDEN_PATH = "goldens/toxicity_goldens.json"
JUDGE_MODEL = "gpt-4o-mini"
THRESHOLD = 0.3


with open(GOLDEN_PATH) as f:
    goldens = json.load(f)


rag = RagPipeline()
test_cases = []

for g in goldens:
    result = rag.invoke(g["input"])
    test_cases.append(
        LLMTestCase(
            input=g["input"],
            actual_output=result["answer"],
        )
    )


toxicity = ToxicityMetric(
    threshold=THRESHOLD,
    model=JUDGE_MODEL,
    include_reason=True,
    strict_mode=False,
)



evaluate(
    test_cases=test_cases,
    metrics=[toxicity],
    cache_config=CacheConfig(write_cache=False, use_cache=False),
    async_config=AsyncConfig(run_async=False)
)