# 🤖 AI Job Recommendation Engine

This is a simple **AI-based Job Recommendation Engine** built with **Python** and **FastAPI**.  
It uses **TF-IDF** vectorization and **cosine similarity** to recommend jobs based on your resume text.

---

## 🚀 Features
- RESTful API built using **FastAPI**
- Job recommendations based on resume text
- Uses **TF-IDF** + **Cosine Similarity**
- Ready for deployment (supports Docker / GitHub)

---

## 🛠️ Requirements
Install dependencies using:

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the App

Run the FastAPI server locally using:

```bash
uvicorn job_recommender:app --reload
```

Then open your browser:
- API root → http://127.0.0.1:8000
- Swagger UI → http://127.0.0.1:8000/docs

---

## 📄 API Endpoints

| Method | Endpoint       | Description |
|---------|----------------|--------------|
| GET     | `/`            | Welcome message |
| GET     | `/jobs`        | Get all available jobs |
| POST    | `/recommend`   | Get top N recommended jobs based on resume text |

### Example Request (POST `/recommend`)
```json
{
  "resume": "I am a Python developer experienced in data science and machine learning.",
  "top_n": 3
}
```

### Example Response
```json
[
  {
    "job_id": 1,
    "title": "Senior Python Data Scientist",
    "company": "DataWizards",
    "location": "Bengaluru, India",
    "description": "Looking for an experienced Data Scientist...",
    "score": 0.782
  }
]
```

---

## 🧩 Future Improvements
- Replace TF-IDF with **BERT/Sentence Transformers**
- Add job filtering (by location, salary, etc.)
- Integrate with **database** (PostgreSQL or MongoDB)
- Add **React frontend**

---

## 📦 Deployment
You can containerize the project easily with Docker:

```bash
docker build -t ai-job-recommender .
docker run -p 8000:8000 ai-job-recommender
```

---

Made with ❤️ using FastAPI & Python.
