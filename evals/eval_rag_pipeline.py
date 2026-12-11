# eval_rag_pipeline.py
from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
)

from src.rag_pipeline import RagPipeline
import json
load_dotenv()

GOLDEN_PATH = "goldens/faithfulness_dataset.json"   
JUDGE_MODEL = "gpt-4o-mini"
THRESHOLD = 0.7


def run(rag):
    with open(GOLDEN_PATH) as f:
        goldens=json.load(f)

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

    result = evaluate(test_cases=test_cases, metrics=metrics)


def run_local():
    """Standalone convenience: build the pipeline, then run."""
    return run(RagPipeline())


if __name__ == "__main__":
    run_local()