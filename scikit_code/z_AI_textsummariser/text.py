from transformers import pipeline

class Summarizer:
    def __init__(self, model_name="facebook/bart-large-cnn"):
        self.summarizer = pipeline("summarization", model=model_name)

    def summarize(self, text, max_length=40, min_length=30, do_sample=False):
        summary = self.summarizer(
            text,
            max_length=max_length,
            min_length=min_length,
            do_sample=do_sample
        )
        return summary[0]['summary_text']

if __name__ == "__main__":
    text = """
    Artificial Intelligence (AI) refers to the simulation of human intelligence 
    in machines that are programmed to think like humans and mimic their actions. 
    The term may also be applied to any machine that exhibits traits associated 
    with a human mind such as learning and problem-solving.
    """
    model = Summarizer(model_name="google/pegasus-xsum")
    print("Summary:\n", model.summarize(text))
