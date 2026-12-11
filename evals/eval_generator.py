from dotenv import load_dotenv
from deepeval.evaluate import CacheConfig
from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric

from src.generator import generate
from evals.harness import load_goldens, summarize_by_metric, print_summary

load_dotenv()

GOLDEN_PATH = "goldens/faithfulness_dataset.json"
JUDGE_MODEL = "gpt-4o-mini"
THRESHOLD = 0.7


def run():
    goldens = load_goldens(GOLDEN_PATH)

    test_cases = []
    for g in goldens:
        context = g["ideal_context"]
        answer = generate(g["query"], context)

        test_cases.append(
            LLMTestCase(
                input=g["query"],
                actual_output=answer,
                retrieval_context=context,
            )
        )

    metrics = [
        FaithfulnessMetric(
            threshold=THRESHOLD,
            model=JUDGE_MODEL,
            include_reason=True,
        ),
        AnswerRelevancyMetric(
            threshold=THRESHOLD,
            model=JUDGE_MODEL,
            include_reason=True,
        ),
    ]

    result = evaluate(test_cases=test_cases, metrics=metrics,cache_config=CacheConfig(
    write_cache=False,
    use_cache=False
))
    return summarize_by_metric(result)


if __name__ == "__main__":
    print_summary("generator", run())
