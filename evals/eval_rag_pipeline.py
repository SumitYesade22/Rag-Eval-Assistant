from dotenv import load_dotenv
from deepeval.evaluate import CacheConfig
from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
)


from src.rag_pipeline import RagPipeline
from evals.harness import load_goldens, summarize_by_metric, print_summary

load_dotenv()

GOLDEN_PATH = "goldens/faithfulness_dataset.json"
JUDGE_MODEL = "gpt-4o-mini"
THRESHOLD = 0.7


def run(rag):
    goldens = load_goldens(GOLDEN_PATH)

    test_cases = []
    for g in goldens:
        result = rag.invoke(g["query"])

        test_cases.append(
            LLMTestCase(
                input=g["query"],
                actual_output=result["answer"],
                retrieval_context=result["context"],
            )
        )

    metrics = [
        ContextualRelevancyMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
        FaithfulnessMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
        AnswerRelevancyMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
    ]

    result = evaluate(test_cases=test_cases, metrics=metrics,cache_config=CacheConfig(
    write_cache=False,
    use_cache=False
))
    return summarize_by_metric(result)


def run_local():
    return run(RagPipeline())


if __name__ == "__main__":
    print_summary("rag_pipeline", run_local())
