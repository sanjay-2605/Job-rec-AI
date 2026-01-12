import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os
from openai import OpenAI

# the newest OpenAI model is "gpt-5" which was released August 7, 2025.
# do not change this unless explicitly requested by the user
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
openai_client = OpenAI(api_key=OPENAI_API_KEY)

# Curated job dataset with job titles and required skills
JOBS_DATA = [
    {
        "job_title": "Data Scientist",
        "skills": "python, machine learning, statistics, pandas, scikit-learn, data analysis, sql, deep learning"
    },
    {
        "job_title": "Frontend Developer",
        "skills": "javascript, react, html, css, typescript, web development, responsive design, git"
    },
    {
        "job_title": "Backend Developer",
        "skills": "python, java, node.js, api development, databases, sql, rest api, microservices"
    },
    {
        "job_title": "Full Stack Developer",
        "skills": "javascript, python, react, node.js, mongodb, sql, html, css, git, rest api"
    },
    {
        "job_title": "DevOps Engineer",
        "skills": "docker, kubernetes, aws, linux, ci/cd, jenkins, terraform, ansible, git"
    },
    {
        "job_title": "Mobile Developer",
        "skills": "react native, flutter, swift, kotlin, mobile development, ios, android, firebase"
    },
    {
        "job_title": "Machine Learning Engineer",
        "skills": "python, tensorflow, pytorch, machine learning, deep learning, neural networks, computer vision, nlp"
    },
    {
        "job_title": "Cloud Architect",
        "skills": "aws, azure, google cloud, cloud computing, architecture design, kubernetes, serverless, networking"
    },
    {
        "job_title": "UI/UX Designer",
        "skills": "figma, adobe xd, user research, prototyping, wireframing, design thinking, responsive design, usability testing"
    },
    {
        "job_title": "Data Engineer",
        "skills": "python, sql, spark, airflow, etl, data pipelines, hadoop, kafka, databases"
    },
    {
        "job_title": "Cybersecurity Analyst",
        "skills": "network security, penetration testing, vulnerability assessment, firewall, encryption, siem, threat analysis"
    },
    {
        "job_title": "Product Manager",
        "skills": "product strategy, agile, roadmap planning, stakeholder management, user stories, analytics, communication"
    },
    {
        "job_title": "QA Engineer",
        "skills": "selenium, automated testing, manual testing, test cases, bug tracking, jira, quality assurance, python"
    },
    {
        "job_title": "Blockchain Developer",
        "skills": "solidity, ethereum, smart contracts, web3, blockchain, cryptocurrency, rust, decentralized applications"
    },
    {
        "job_title": "Business Analyst",
        "skills": "data analysis, excel, sql, business intelligence, requirements gathering, reporting, stakeholder communication"
    },
    {
        "job_title": "AI Research Scientist",
        "skills": "machine learning, deep learning, research, python, pytorch, tensorflow, mathematics, nlp, computer vision"
    },
    {
        "job_title": "Game Developer",
        "skills": "unity, unreal engine, c++, c#, game design, 3d modeling, physics, game mechanics"
    },
    {
        "job_title": "Site Reliability Engineer",
        "skills": "linux, python, monitoring, kubernetes, docker, incident management, automation, cloud platforms"
    }
]

def calculate_job_matches(user_skills):
    """
    Use TF-IDF and cosine similarity to find matching jobs
    """
    # Create DataFrame from jobs data
    df_jobs = pd.DataFrame(JOBS_DATA)
    
    # Combine user skills with job skills for vectorization
    all_texts = [user_skills.lower()] + df_jobs['skills'].tolist()
    
    # Create TF-IDF vectorizer
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(all_texts)
    
    # Calculate cosine similarity between user skills and all jobs
    user_vector = tfidf_matrix[0:1]
    job_vectors = tfidf_matrix[1:]
    
    similarities = cosine_similarity(user_vector, job_vectors)[0]
    
    # Add similarity scores to dataframe
    df_jobs['match_score'] = similarities
    
    # Sort by match score and get top 3
    top_matches = df_jobs.nlargest(3, 'match_score')
    
    return top_matches

def generate_career_tip(user_skills):
    """
    Generate personalized career tip using OpenAI based on user skills
    """
    try:
        prompt = f"Based on these skills: {user_skills}, provide a short, actionable career tip (2-3 sentences max) to help advance their career."
        
        response = openai_client.chat.completions.create(
            model="gpt-5",
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful career advisor. Provide concise, actionable career advice."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            max_completion_tokens=150
        )
        
        return response.choices[0].message.content
    except Exception as e:
        return f"Unable to generate career tip at this time. Please try again later."

# Streamlit UI
st.set_page_config(page_title="AI Job Recommendation System", page_icon="💼", layout="wide")

st.title("💼 AI Job Recommendation System")
st.markdown("### Find your perfect job match using AI-powered recommendations")

st.divider()

# User input section
st.subheader("🔍 Enter Your Skills")
st.markdown("Enter your skills separated by commas (e.g., python, machine learning, data analysis)")

user_skills_input = st.text_area(
    "Your Skills:",
    placeholder="python, javascript, react, sql, git...",
    height=100,
    help="List all your technical and professional skills separated by commas"
)

# Search button
if st.button("Find Matching Jobs", type="primary", use_container_width=True):
    if user_skills_input.strip():
        with st.spinner("Analyzing your skills and finding the best matches..."):
            # Get job recommendations
            top_matches = calculate_job_matches(user_skills_input)
            
            # Generate career tip
            career_tip = generate_career_tip(user_skills_input)
        
        st.divider()
        
        # Display results
        st.subheader("✨ Top 3 Job Recommendations")
        
        # Display each job match
        for idx, row in top_matches.iterrows():
            match_percentage = row['match_score'] * 100
            
            # Create columns for better layout
            col1, col2 = st.columns([3, 1])
            
            with col1:
                st.markdown(f"### {row['job_title']}")
                st.markdown(f"**Required Skills:** {row['skills']}")
            
            with col2:
                # Display match score with color coding
                if match_percentage >= 70:
                    color = "green"
                elif match_percentage >= 50:
                    color = "orange"
                else:
                    color = "red"
                
                st.metric(
                    label="Match Score",
                    value=f"{match_percentage:.1f}%"
                )
            
            # Progress bar for visual representation
            st.progress(float(row['match_score']))
            st.divider()
        
        # Display AI-generated career tip
        st.subheader("💡 Personalized Career Tip")
        st.info(career_tip)
        
    else:
        st.warning("⚠️ Please enter your skills to get job recommendations.")

# Sidebar with information
with st.sidebar:
    st.header("ℹ️ About")
    st.markdown("""
    This AI-powered system helps you find jobs that match your skills using:
    
    - **TF-IDF Vectorization**: Converts skills into numerical representations
    - **Cosine Similarity**: Measures how similar your skills are to job requirements
    - **AI Career Tips**: Personalized advice powered by OpenAI
    
    ### How to Use:
    1. Enter your skills separated by commas
    2. Click "Find Matching Jobs"
    3. Review your top 3 job matches
    4. Get personalized career advice
    """)
    
    st.divider()
    
    st.markdown("### Match Score Guide")
    st.markdown("""
    - **70%+**: Excellent match
    - **50-69%**: Good match
    - **Below 50%**: Consider skill development
    """)
