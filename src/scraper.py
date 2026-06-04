import praw
import json
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Client_ID, Client_secret, USER_AGENT, SUBREDDIT, POST_LIMIT, DATA_PATH

def init_reddit():
    return praw.Reddit(
        client_id=Client_ID,
        client_secret=Client_secret,
        user_agent=USER_AGENT
    )

def scrape_comment_pairs(reddit):
    subreddit = reddit.subreddit(SUBREDDIT)
    pairs = []
    
    for post in subreddit.hot(limit=POST_LIMIT):
        print(f"Scaping post: {post.title[:50]}")
        post.comments.replace_more(limit=0)
        for comment in post.comments.list():
            if comment.parent_id.startswith("t1_"):
                parent = comment.parent()
                if hasattr(parent, 'body') and len(parent.body) > 3 and len(comment.body) > 3:
                    pairs.append({
                        "prompt": parent.body,
                        "response": comment.body
                    })
    
    return pairs

def save_pairs(pairs):
    os.makedirs(DATA_PATH, exist_ok=True)
    path = os.path.join(DATA_PATH, "comment_pairs.json")
    with open(path, "w") as f:
        json.dump(pairs, f, indent=2)
    print(f"Saved {len(pairs)} pairs to {path}")

if __name__ == "__main__":
    reddit = init_reddit()
    pairs = scrape_comment_pairs(reddit)
    save_pairs(pairs)