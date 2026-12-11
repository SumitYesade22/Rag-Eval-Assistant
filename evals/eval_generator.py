

from dotenv import load_dotenv
from deepeval.evaluate import CacheConfig, DisplayConfig
from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric

from src.generator import generate   # your generator: generate(query, context) -> answer
import json
load_dotenv()

GOLDEN_PATH = "goldens/faithfulness_dataset.json"
JUDGE_MODEL = "gpt-4o-mini"
THRESHOLD = 0.7


def run():
    with open(GOLDEN_PATH) as f:
        goldens=json.load(f)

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

    result = evaluate(test_cases=test_cases, metrics=metrics,cache_config=CacheConfig(write_cache=False))


if __name__ == "__main__":
    run()