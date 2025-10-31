# job_recommender.py
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ============== Sample Job Data ==============
jobs_data = [
    {
        "job_id": 1,
        "title": "Senior Python Data Scientist",
        "company": "DataWizards",
        "location": "Bengaluru, India",
        "description": "Looking for an experienced Data Scientist with strong Python, pandas, scikit-learn, SQL and machine learning experience. Knowledge of deep learning (PyTorch/TensorFlow) is a plus."
    },
    {
        "job_id": 2,
        "title": "Frontend Engineer (React)",
        "company": "UIWorks",
        "location": "Remote",
        "description": "Frontend developer skilled in React, JavaScript (ES6+), HTML5, CSS3, responsive design and REST APIs. Experience with Typescript preferred."
    },
    {
        "job_id": 3,
        "title": "Backend Engineer - Java",
        "company": "CloudServe",
        "location": "Hyderabad, India",
        "description": "Backend engineer with Java, Spring Boot, microservices, RESTful APIs, SQL and Docker/Kubernetes experience."
    },
    {
        "job_id": 4,
        "title": "Machine Learning Engineer",
        "company": "PredictAI",
        "location": "Pune, India",
        "description": "ML Engineer required with experience in Python, TensorFlow or PyTorch, model deployment, MLOps, Docker and cloud platforms (AWS/GCP)."
    },
    {
        "job_id": 5,
        "title": "Data Analyst",
        "company": "RetailInsights",
        "location": "Mumbai, India",
        "description": "Data Analyst proficient in SQL, Excel, Tableau/PowerBI, basic Python (pandas), and strong business sense to drive analytics for retail."
    }
]

jobs_df = pd.DataFrame(jobs_data)

# ============== Utility Functions ==============
def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s\+\#\.-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# Create a TF-IDF model
jobs_df["text"] = jobs_df["title"] + " " + jobs_df["description"] + " " + jobs_df["location"]
jobs_df["clean_text"] = jobs_df["text"].apply(clean_text)
vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
job_tfidf = vectorizer.fit_transform(jobs_df["clean_text"])

# ============== FastAPI Setup ==============
app = FastAPI(title="AI Job Recommendation Engine")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============== Request/Response Models ==============
class RecommendRequest(BaseModel):
    resume: str
    top_n: int = 5


class JobOut(BaseModel):
    job_id: int
    title: str
    company: str
    location: str
    description: str
    score: float


# ============== Recommendation Logic ==============
def recommend_jobs(resume_text: str, top_n: int = 5):
    resume_clean = clean_text(resume_text)
    resume_vec = vectorizer.transform([resume_clean])
    sims = cosine_similarity(resume_vec, job_tfidf).flatten()
    jobs_df["score"] = sims
    ranked = jobs_df.sort_values("score", ascending=False).head(top_n)
    return ranked.to_dict(orient="records")


# ============== API Endpoints ==============
@app.get("/")
def home():
    return {"message": "Welcome to the AI Job Recommendation Engine!"}


@app.get("/jobs")
def list_jobs():
    return jobs_data


@app.post("/recommend", response_model=list[JobOut])
def recommend(req: RecommendRequest):
    try:
        recommendations = recommend_jobs(req.resume, req.top_n)
        return recommendations
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Run this app using:
# uvicorn job_recommender:app --reload
