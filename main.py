# sentiment_reviews.py

from transformers import pipeline

# Load sentiment-analysis pipeline
sentiment_analyzer = pipeline("sentiment-analysis")

def analyze_review(review):
    result = sentiment_analyzer(review)[0]
    label = result['label']
    score = result['score']
    return label, score

def main():
    print("=== Product Review Sentiment Analysis ===")
    while True:
        review = input("\nEnter product review (or type 'exit' to quit): ")
        if review.lower() == "exit":
            print("Exiting...")
            break
        label, score = analyze_review(review)
        print(f"Sentiment: {label}")
        print(f"Confidence: {score:.2f}")

if __name__ == "__main__":
    main()
