######################################################---- BART ----###########################################
# from transformers import pipeline
#
# # Load summarization pipeline with BART
# summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
#
# text = """
# Artificial Intelligence (AI) refers to the simulation of human intelligence in machines
# that are programmed to think like humans and mimic their actions. The term may also be
# applied to any machine that exhibits traits associated with a human mind such as
# learning and problem-solving.
# """
#
# # Generate summary
# summary = summarizer(text, max_length=60, min_length=25, do_sample=False)
#
# print("Original Text:\n", text)
# print("\nSummary:\n", summary[0]['summary_text'])

######################################################---- pegasus ----###########################################

from transformers import pipeline

summarizer = pipeline("summarization", model="google/pegasus-xsum")

text = """Artificial Intelligence (AI) refers to the simulation of human intelligence 
in machines that are programmed to think like humans and mimic their actions. 
It may also be applied to any machine that exhibits traits like learning and problem-solving."""

summary = summarizer(text, max_length=25, min_length=10, do_sample=True)
print(summary[0]['summary_text'])
