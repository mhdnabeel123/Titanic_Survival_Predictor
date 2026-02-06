import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import time
import random
warnings.filterwarnings('ignore')

# Set page config
st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS with animations
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');
    
    * {
        font-family: 'Poppins', sans-serif;
    }
    
    .main-header {
        font-size: 3.5rem;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 1rem;
        padding: 1rem;
        background: linear-gradient(90deg, #1E3A8A 0%, #3B82F6 50%, #10B981 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        text-shadow: 0 2px 10px rgba(30, 58, 138, 0.2);
        animation: titleGlow 3s ease-in-out infinite alternate;
    }
    
    @keyframes titleGlow {
        from {
            text-shadow: 0 2px 10px rgba(30, 58, 138, 0.2);
        }
        to {
            text-shadow: 0 5px 20px rgba(30, 58, 138, 0.4), 0 0 30px rgba(59, 130, 246, 0.2);
        }
    }
    
    .sub-header {
        font-size: 2rem;
        color: #374151;
        margin-bottom: 1rem;
        padding-bottom: 0.5rem;
        font-weight: 700;
        position: relative;
        animation: slideIn 1s ease-out;
    }
    
    .sub-header::after {
        content: '';
        position: absolute;
        bottom: 0;
        left: 0;
        width: 100px;
        height: 4px;
        background: linear-gradient(90deg, #3B82F6, #10B981);
        border-radius: 2px;
        animation: expandWidth 1.5s ease-out;
    }
    
    @keyframes slideIn {
        from {
            transform: translateY(-20px);
            opacity: 0;
        }
        to {
            transform: translateY(0);
            opacity: 1;
        }
    }
    
    @keyframes expandWidth {
        from {
            width: 0;
        }
        to {
            width: 100px;
        }
    }
    
    .card {
        background: rgba(255, 255, 255, 0.95);
        padding: 2rem;
        border-radius: 20px;
        border: none;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.1);
        margin-bottom: 2rem;
        backdrop-filter: blur(10px);
        transition: all 0.3s ease;
        animation: cardFloat 0.5s ease-out;
        position: relative;
        overflow: hidden;
    }
    
    .card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        width: 100%;
        height: 5px;
        background: linear-gradient(90deg, #3B82F6, #10B981);
    }
    
    .card:hover {
        transform: translateY(-5px);
        box-shadow: 0 15px 40px rgba(0, 0, 0, 0.15);
    }
    
    @keyframes cardFloat {
        from {
            transform: translateY(20px);
            opacity: 0;
        }
        to {
            transform: translateY(0);
            opacity: 1;
        }
    }
    
    .survived-card {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.95), rgba(5, 150, 105, 0.95));
        color: white;
        padding: 2.5rem;
        border-radius: 20px;
        text-align: center;
        animation: pulseSuccess 2s infinite, cardFloat 0.5s ease-out;
        box-shadow: 0 10px 30px rgba(16, 185, 129, 0.3);
        position: relative;
        overflow: hidden;
    }
    
    .survived-card::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: linear-gradient(45deg, transparent, rgba(255, 255, 255, 0.1), transparent);
        animation: shine 3s infinite;
    }
    
    .not-survived-card {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.95), rgba(220, 38, 38, 0.95));
        color: white;
        padding: 2.5rem;
        border-radius: 20px;
        text-align: center;
        animation: pulseDanger 2s infinite, cardFloat 0.5s ease-out;
        box-shadow: 0 10px 30px rgba(239, 68, 68, 0.3);
        position: relative;
        overflow: hidden;
    }
    
    .not-survived-card::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: linear-gradient(45deg, transparent, rgba(255, 255, 255, 0.1), transparent);
        animation: shine 3s infinite;
    }
    
    @keyframes pulseSuccess {
        0%, 100% { transform: scale(1); box-shadow: 0 10px 30px rgba(16, 185, 129, 0.3); }
        50% { transform: scale(1.02); box-shadow: 0 15px 40px rgba(16, 185, 129, 0.4); }
    }
    
    @keyframes pulseDanger {
        0%, 100% { transform: scale(1); box-shadow: 0 10px 30px rgba(239, 68, 68, 0.3); }
        50% { transform: scale(1.02); box-shadow: 0 15px 40px rgba(239, 68, 68, 0.4); }
    }
    
    @keyframes shine {
        0% { transform: translateX(-100%) translateY(-100%) rotate(45deg); }
        100% { transform: translateX(100%) translateY(100%) rotate(45deg); }
    }
    
    .stButton>button {
        background: linear-gradient(90deg, #1E3A8A 0%, #3B82F6 100%);
        color: white;
        border: none;
        padding: 1rem 2.5rem;
        border-radius: 15px;
        font-weight: 600;
        font-size: 1.1rem;
        transition: all 0.3s;
        position: relative;
        overflow: hidden;
        box-shadow: 0 5px 15px rgba(59, 130, 246, 0.3);
    }
    
    .stButton>button::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.2), transparent);
        transition: 0.5s;
    }
    
    .stButton>button:hover {
        transform: translateY(-3px);
        box-shadow: 0 10px 25px rgba(59, 130, 246, 0.4);
    }
    
    .stButton>button:hover::before {
        left: 100%;
    }
    
    .stButton>button:active {
        transform: translateY(-1px);
    }
    
    .info-box {
        background: linear-gradient(135deg, rgba(224, 242, 254, 0.9), rgba(186, 230, 253, 0.9));
        padding: 2rem;
        border-radius: 15px;
        border-left: 8px solid #0EA5E9;
        margin: 2rem 0;
        animation: slideInLeft 1s ease-out;
        box-shadow: 0 5px 20px rgba(14, 165, 233, 0.1);
    }
    
    @keyframes slideInLeft {
        from {
            transform: translateX(-50px);
            opacity: 0;
        }
        to {
            transform: translateX(0);
            opacity: 1;
        }
    }
    
    .metric-card {
        background: linear-gradient(135deg, rgba(59, 130, 246, 0.9), rgba(99, 102, 241, 0.9));
        color: white;
        padding: 1.5rem;
        border-radius: 15px;
        text-align: center;
        animation: metricPop 0.5s ease-out;
        box-shadow: 0 5px 15px rgba(59, 130, 246, 0.2);
        transition: all 0.3s;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 10px 25px rgba(59, 130, 246, 0.3);
    }
    
    @keyframes metricPop {
        0% {
            transform: scale(0.8);
            opacity: 0;
        }
        100% {
            transform: scale(1);
            opacity: 1;
        }
    }
    
    .floating-animation {
        animation: floating 3s ease-in-out infinite;
    }
    
    @keyframes floating {
        0%, 100% { transform: translateY(0); }
        50% { transform: translateY(-10px); }
    }
    
    .progress-bar {
        height: 10px;
        background: linear-gradient(90deg, #3B82F6, #10B981);
        border-radius: 5px;
        animation: progressFill 2s ease-out;
    }
    
    @keyframes progressFill {
        from { width: 0%; }
        to { width: 100%; }
    }
    
    .sidebar {
        background: linear-gradient(180deg, #1E3A8A 0%, #3B82F6 100%);
        padding: 2rem;
        border-radius: 0 20px 20px 0;
        box-shadow: 5px 0 20px rgba(0, 0, 0, 0.1);
    }
    
    .tab-content {
        animation: fadeIn 0.5s ease-out;
    }
    
    @keyframes fadeIn {
        from {
            opacity: 0;
        }
        to {
            opacity: 1;
        }
    }
    
    .glow-text {
        text-shadow: 0 0 10px currentColor;
        animation: glowPulse 2s infinite alternate;
    }
    
    @keyframes glowPulse {
        from {
            text-shadow: 0 0 5px currentColor;
        }
        to {
            text-shadow: 0 0 20px currentColor, 0 0 30px currentColor;
        }
    }
    
    .emoji-large {
        font-size: 8rem;
        text-align: center;
        animation: floating 3s ease-in-out infinite;
        display: block;
        margin: 1rem auto;
    }
    
    .pulse-emoji {
        animation: pulseSuccess 2s infinite;
        display: inline-block;
    }
    
    .success-emoji {
        animation: pulseSuccess 1.5s infinite;
        display: inline-block;
    }
    
    .danger-emoji {
        animation: pulseDanger 1.5s infinite;
        display: inline-block;
    }
    
    .floating-element {
        position: fixed;
        width: 50px;
        height: 50px;
        background: linear-gradient(45deg, #3B82F6, #10B981);
        border-radius: 50%;
        opacity: 0.1;
        z-index: -1;
        animation: floating 10s ease-in-out infinite;
    }
</style>
""", unsafe_allow_html=True)

# Title with animation
st.markdown('<h1 class="main-header">🚢 Titanic Survival Predictor</h1>', unsafe_allow_html=True)
st.markdown("""
<div style="text-align: center; margin-bottom: 3rem; color: #6B7280; font-size: 1.2rem; animation: fadeIn 1s ease-out;">
    Discover your fate on the legendary Titanic voyage with AI-powered predictions
</div>
""", unsafe_allow_html=True)

@st.cache_data
def load_and_preprocess_data():
    """Load and preprocess the Titanic dataset"""
    try:
        # Show loading animation
        with st.spinner("Loading Titanic dataset..."):
            # Simulate loading animation
            progress_bar = st.progress(0)
            for i in range(100):
                time.sleep(0.01)
                progress_bar.progress(i + 1)
            
            # Load data
            df = pd.read_csv('Titanic-Dataset (1).csv')
            
            # Create a copy for display
            df_display = df.copy()
            
            # Add FamilySize to df_display for visualization
            df_display['FamilySize'] = df_display['SibSp'] + df_display['Parch'] + 1
            
            # Feature Engineering for model
            # Extract Title from Name - Fixed escape sequence
            df['Title'] = df['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False)
            
            # Group titles
            title_mapping = {
                'Mr': 'Mr',
                'Miss': 'Miss', 
                'Mrs': 'Mrs',
                'Master': 'Master',
                'Dr': 'Rare',
                'Rev': 'Rare',
                'Col': 'Rare',
                'Major': 'Rare',
                'Mlle': 'Miss',
                'Countess': 'Rare',
                'Ms': 'Miss',
                'Lady': 'Rare',
                'Jonkheer': 'Rare',
                'Don': 'Rare',
                'Dona': 'Rare',
                'Mme': 'Mrs',
                'Capt': 'Rare',
                'Sir': 'Rare'
            }
            df['Title'] = df['Title'].map(title_mapping)
            
            # Fill missing Age based on Title and Pclass
            df['Age'] = df.groupby(['Title', 'Pclass'])['Age'].transform(lambda x: x.fillna(x.median()))
            df['Age'].fillna(df['Age'].median(), inplace=True)
            
            # Fill other missing values
            df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
            df['Fare'].fillna(df['Fare'].median(), inplace=True)
            
            # Create new features
            df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
            df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
            df['HasFamily'] = (df['FamilySize'] > 1).astype(int)
            df['Age*Class'] = df['Age'] * df['Pclass']
            
            # Create Age bins
            df['AgeBin'] = pd.cut(df['Age'], bins=[0, 12, 18, 35, 60, 100], 
                                  labels=['Child', 'Teen', 'Young Adult', 'Adult', 'Senior'])
            
            # Cabin feature
            df['HasCabin'] = df['Cabin'].notna().astype(int)
            
            # Encode categorical variables
            label_encoders = {}
            categorical_features = ['Sex', 'Embarked', 'Title', 'AgeBin']
            
            for col in categorical_features:
                if col in df.columns:
                    le = LabelEncoder()
                    df[col] = le.fit_transform(df[col].astype(str))
                    label_encoders[col] = le
            
            # Select final features
            features = [
                'Pclass', 'Sex', 'Age', 'HasFamily', 'Title',
                'Age*Class', 'HasCabin', 'AgeBin'
            ]
            
            # Ensure all features exist
            features = [f for f in features if f in df.columns]
            
            X = df[features]
            y = df['Survived']
            
            # Scale numerical features
            scaler = StandardScaler()
            numerical_features = ['Age', 'Age*Class']
            numerical_features = [f for f in numerical_features if f in features]
            
            if numerical_features:
                X[numerical_features] = scaler.fit_transform(X[numerical_features])
            
            st.success("✅ Data loaded and preprocessed successfully!")
            return df, X, y, label_encoders, features, df_display, scaler
            
    except Exception as e:
        st.error(f"❌ Error loading data: {str(e)}")
        st.stop()

@st.cache_resource
def train_best_model(X_train, y_train):
    """Train the best model (Random Forest)"""
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    return model

# Load and preprocess data
df, X, y, label_encoders, features, df_display, scaler = load_and_preprocess_data()

# Sidebar - Simplified User Input
with st.sidebar:
    st.markdown("""
    <div style="text-align: center; margin-bottom: 2rem;">
        <h2 style="color: white; animation: slideIn 1s ease-out;">👤 Passenger Details</h2>
    </div>
    """, unsafe_allow_html=True)
    
    # Simplified inputs - only essential features
    pclass = st.selectbox("Passenger Class", [1, 2, 3], 
                          format_func=lambda x: f"{'👑 First Class' if x == 1 else '💼 Second Class' if x == 2 else '🎪 Third Class'}",
                          help="Your ticket class determines your deck location and lifeboat access")
    
    sex = st.radio("Gender", ["female", "male"],
                   format_func=lambda x: f"👩 Female" if x == "female" else f"👨 Male",
                   help="Gender was a major factor in survival due to 'women and children first' policy")
    
    age = st.slider("Age", 0, 100, 30,
                   help="Age affects survival chances, with children given priority")
    
    # Family status - simplified to single question
    has_family = st.radio("Traveling with Family?", 
                          ["No (Traveling Alone)", "Yes (With Family)"],
                          help="Family members often stayed together during evacuation")
    
    st.markdown("---")
    
    # Animated buttons
    col1, col2 = st.columns(2)
    with col1:
        train_button = st.button("🚀 Train Model", use_container_width=True)
    with col2:
        predict_button = st.button("🔮 Predict", use_container_width=True, type="primary")
    
    st.markdown("---")
    
    # Quick stats with animations
    st.markdown("""
    <div style="text-align: center;">
        <h3 style="color: white; animation: slideIn 1s ease-out;">📊 Quick Stats</h3>
    </div>
    """, unsafe_allow_html=True)
    
    col_stat1, col_stat2, col_stat3 = st.columns(3)
    with col_stat1:
        st.markdown('<div class="metric-card floating-animation">', unsafe_allow_html=True)
        st.metric("Total Passengers", f"{len(df):,}")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col_stat2:
        st.markdown('<div class="metric-card floating-animation">', unsafe_allow_html=True)
        st.metric("Survival Rate", f"{(y.mean()*100):.1f}%")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col_stat3:
        st.markdown('<div class="metric-card floating-animation">', unsafe_allow_html=True)
        st.metric("Best Model", "Random Forest")
        st.markdown('</div>', unsafe_allow_html=True)

# Main content area
tab1, tab2 = st.tabs(["📊 Data Insights", "🔮 Predict Survival"])

with tab1:
    st.markdown('<h3 class="sub-header">Titanic Dataset Insights</h3>', unsafe_allow_html=True)
    
    # Animated hero section
    col_hero1, col_hero2 = st.columns([2, 1])
    with col_hero1:
        st.markdown('<div class="info-box">', unsafe_allow_html=True)
        st.markdown("### 🎯 Key Historical Insights")
        st.markdown("""
        <div style="font-size: 1.1rem; line-height: 1.8;">
        ⭐ <b>Women</b> had <span class="glow-text" style="color: #10B981;">74.2%</span> survival rate vs <span class="glow-text" style="color: #EF4444;">18.9%</span> for men<br>
        ⭐ <b>1st Class</b> passengers had <span class="glow-text" style="color: #10B981;">62.9%</span> survival rate<br>
        ⭐ <b>3rd Class</b> passengers had only <span class="glow-text" style="color: #EF4444;">24.2%</span> survival rate<br>
        ⭐ <b>Children</b> under 12 had <span class="glow-text" style="color: #10B981;">59.0%</span> survival rate<br>
        ⭐ <b>Traveling alone</b> increased survival chances for some groups
        </div>
        """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col_hero2:
        # Large emoji animation
        st.markdown('<div class="emoji-large">🚢</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### 📈 Survival by Passenger Class")
        
        survival_by_class = df_display.groupby('Pclass')['Survived'].mean() * 100
        colors = ['#3B82F6', '#10B981', '#EF4444']
        
        fig1 = go.Figure()
        fig1.add_trace(go.Bar(
            x=['First Class', 'Second Class', 'Third Class'],
            y=survival_by_class.values,
            marker_color=colors,
            text=[f'{val:.1f}%' for val in survival_by_class.values],
            textposition='auto',
            marker_line_color='white',
            marker_line_width=2
        ))
        
        fig1.update_layout(
            xaxis_title="Passenger Class",
            yaxis_title="Survival Rate (%)",
            yaxis_range=[0, 100],
            showlegend=False,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(size=12)
        )
        
        st.plotly_chart(fig1, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### 👨‍👩‍👧‍👦 Survival by Family Status")
        
        # Calculate survival by family status
        df_display['FamilyStatus'] = df_display['FamilySize'].apply(lambda x: 'With Family' if x > 1 else 'Alone')
        survival_by_family = df_display.groupby('FamilyStatus')['Survived'].mean() * 100
        
        fig3 = go.Figure()
        fig3.add_trace(go.Bar(
            x=survival_by_family.index,
            y=survival_by_family.values,
            marker_color=['#8B5CF6', '#F59E0B'],
            text=[f'{val:.1f}%' for val in survival_by_family.values],
            textposition='auto',
            marker_line_color='white',
            marker_line_width=2
        ))
        
        fig3.update_layout(
            xaxis_title="Family Status",
            yaxis_title="Survival Rate (%)",
            yaxis_range=[0, 100],
            showlegend=False,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)'
        )
        
        st.plotly_chart(fig3, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### ♀️♂️ Survival by Gender")
        
        df_display['Sex'] = df_display['Sex'].map({'male': 'Male', 'female': 'Female'})
        survival_by_sex = df_display.groupby('Sex')['Survived'].mean() * 100
        
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(
            x=survival_by_sex.index,
            y=survival_by_sex.values,
            marker_color=['#EC4899', '#6366F1'],
            text=[f'{val:.1f}%' for val in survival_by_sex.values],
            textposition='auto',
            marker_line_color='white',
            marker_line_width=2
        ))
        
        fig2.update_layout(
            xaxis_title="Gender",
            yaxis_title="Survival Rate (%)",
            yaxis_range=[0, 100],
            showlegend=False,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)'
        )
        
        st.plotly_chart(fig2, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### 📊 Age Distribution by Survival")
        
        fig4 = px.histogram(df_display, x='Age', color='Survived',
                           nbins=30, barmode='overlay',
                           color_discrete_map={0: '#EF4444', 1: '#10B981'},
                           opacity=0.7)
        
        fig4.update_layout(
            xaxis_title="Age",
            yaxis_title="Count",
            legend_title="Survived",
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)'
        )
        
        st.plotly_chart(fig4, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Model info with animations
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### 🏆 AI Model: Random Forest Algorithm")
    
    col_info1, col_info2, col_info3 = st.columns(3)
    
    with col_info1:
        st.markdown("""
        <div style="text-align: center;">
            <h4 style="color: #3B82F6;">🎯 Why Random Forest?</h4>
            <div style="font-size: 0.9rem; line-height: 1.6;">
            • Most accurate predictions<br>
            • Handles complex patterns<br>
            • Robust to overfitting<br>
            • Provides feature importance
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col_info2:
        st.markdown("""
        <div style="text-align: center;">
            <h4 style="color: #10B981;">🔑 Key Features Used</h4>
            <div style="font-size: 0.9rem; line-height: 1.6;">
            1. Passenger Class<br>
            2. Gender<br>
            3. Age<br>
            4. Family Status<br>
            5. Title<br>
            6. Age × Class
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col_info3:
        if 'model' in st.session_state:
            st.markdown("""
            <div style="text-align: center;">
                <h4 style="color: #8B5CF6;">📈 Model Performance</h4>
                <div style="font-size: 0.9rem;">
                <div style="background: linear-gradient(90deg, #3B82F6, #10B981); padding: 10px; border-radius: 10px; margin: 10px 0; animation: pulseSuccess 2s infinite;">
                    Accuracy: {:.1f}%
                </div>
                Features: {}<br>
                Training Samples: {:,}
                </div>
            </div>
            """.format(st.session_state.model_accuracy, len(features), len(st.session_state.X_train)), unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="text-align: center;">
                <h4 style="color: #F59E0B;">⚡ Ready to Train</h4>
                <div style="font-size: 0.9rem;">
                Click 'Train Model' button<br>
                to start AI training<br>
                <br>
                <div style="animation: floating 3s ease-in-out infinite;">👇</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)

with tab2:
    st.markdown('<h3 class="sub-header">🔮 Predict Your Survival</h3>', unsafe_allow_html=True)
    
    if train_button or 'model' not in st.session_state:
        # Show loading animation
        with st.spinner("Training AI model..."):
            # Animated progress bar
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            # Convert to numpy arrays to avoid the writeable flag issue
            X_array = X.values if hasattr(X, 'values') else X
            y_array = y.values if hasattr(y, 'values') else y
            
            # Split data with explicit numpy arrays
            X_train, X_test, y_train, y_test = train_test_split(
                X_array, y_array, test_size=0.2, random_state=42, stratify=y_array
            )
            
            # Convert back to pandas for compatibility with model
            X_train = pd.DataFrame(X_train, columns=features)
            X_test = pd.DataFrame(X_test, columns=features)
            y_train = pd.Series(y_train)
            y_test = pd.Series(y_test)
            
            # Simulate training progress
            for i in range(0, 101, 10):
                progress_bar.progress(i)
                status_text.text(f"Training model... {i}%")
                time.sleep(0.1)
            
            # Train the best model
            model = train_best_model(X_train, y_train)
            
            # Calculate accuracy
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred) * 100
            
            # Store in session state
            st.session_state.model = model
            st.session_state.model_accuracy = accuracy
            st.session_state.X_train = X_train
            st.session_state.y_train = y_train
            st.session_state.X_test = X_test
            st.session_state.y_test = y_test
            
            progress_bar.progress(100)
            status_text.text("✅ Model trained successfully!")
            time.sleep(0.5)
            status_text.empty()
            
            st.success(f"🎉 **AI Model Trained!** Accuracy: {accuracy:.1f}%")
    
    if predict_button:
        if 'model' not in st.session_state:
            st.warning("⚠️ Please train the model first using the 'Train Model' button.")
        else:
            # Show loading animation
            with st.spinner("Analyzing passenger data..."):
                time.sleep(1)
                
                # Prepare input data
                has_family_bool = 1 if "Yes" in has_family else 0
                
                # Determine title based on gender and age
                if sex == 'female':
                    title = 'Mrs' if age >= 18 else 'Miss'
                else:
                    title = 'Mr' if age >= 18 else 'Master'
                
                # Calculate derived features
                age_class = age * pclass
                
                # Encode categorical variables
                sex_encoded = label_encoders['Sex'].transform([sex])[0]
                title_encoded = label_encoders['Title'].transform([title])[0]
                
                # Create AgeBin
                age_bins = [0, 12, 18, 35, 60, 100]
                age_labels = ['Child', 'Teen', 'Young Adult', 'Adult', 'Senior']
                age_bin = pd.cut([age], bins=age_bins, labels=age_labels)[0]
                age_bin_encoded = label_encoders['AgeBin'].transform([str(age_bin)])[0]
                
                # Create input array
                input_data = pd.DataFrame([{
                    'Pclass': pclass,
                    'Sex': sex_encoded,
                    'Age': age,
                    'HasFamily': has_family_bool,
                    'Title': title_encoded,
                    'Age*Class': age_class,
                    'HasCabin': 0,
                    'AgeBin': age_bin_encoded
                }])
                
                # Scale numerical features
                numerical_features = ['Age', 'Age*Class']
                input_data[numerical_features] = scaler.transform(input_data[numerical_features])
                
                # Make prediction
                model = st.session_state.model
                prediction = model.predict(input_data)[0]
                prediction_proba = model.predict_proba(input_data)[0]
            
            # Display results with animations
            st.markdown("## 📋 Prediction Results")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.markdown("### 👤 Passenger Profile")
                
                # Profile with icons
                profile_html = f"""
                <div style="font-size: 1.1rem; line-height: 2.5;">
                <div style="display: flex; align-items: center; gap: 10px;">
                    <span style="font-size: 1.5rem;">{"👑" if pclass == 1 else "💼" if pclass == 2 else "🎪"}</span>
                    <span><b>Passenger Class:</b> {'First' if pclass == 1 else 'Second' if pclass == 2 else 'Third'} Class</span>
                </div>
                <div style="display: flex; align-items: center; gap: 10px;">
                    <span style="font-size: 1.5rem;">{"👩" if sex == "female" else "👨"}</span>
                    <span><b>Gender:</b> {"Female" if sex == "female" else "Male"}</span>
                </div>
                <div style="display: flex; align-items: center; gap: 10px;">
                    <span style="font-size: 1.5rem;">🎂</span>
                    <span><b>Age:</b> {age} years ({age_bin})</span>
                </div>
                <div style="display: flex; align-items: center; gap: 10px;">
                    <span style="font-size: 1.5rem;">{"👨‍👩‍👧‍👦" if has_family_bool == 1 else "👤"}</span>
                    <span><b>Family Status:</b> {"With Family" if has_family_bool == 1 else "Traveling Alone"}</span>
                </div>
                <div style="display: flex; align-items: center; gap: 10px;">
                    <span style="font-size: 1.5rem;">🏷️</span>
                    <span><b>Title:</b> {title}</span>
                </div>
                <div style="display: flex; align-items: center; gap: 10px;">
                    <span style="font-size: 1.5rem;">{"🟢" if sex == 'female' or age < 18 or pclass == 1 else "🔴"}</span>
                    <span><b>Survival Factors:</b> {"High priority" if sex == 'female' or age < 18 or pclass == 1 else "Standard priority"}</span>
                </div>
                </div>
                """
                st.markdown(profile_html, unsafe_allow_html=True)
                
                # Historical context with animations
                st.markdown("---")
                st.markdown("#### 📜 Historical Context:")
                
                context_items = []
                if sex == 'female':
                    context_items.append("🔹 **Women first policy** - Highest priority for lifeboats")
                if pclass == 1:
                    context_items.append("🔹 **Upper deck access** - Better lifeboat proximity")
                elif pclass == 3:
                    context_items.append("🔹 **Lower deck location** - Harder evacuation route")
                if age < 12:
                    context_items.append("🔹 **Child priority** - Special evacuation consideration")
                if has_family_bool == 1:
                    context_items.append("🔹 **Family bonds** - Often stayed together")
                
                for idx, item in enumerate(context_items):
                    st.markdown(f'<div style="animation: slideInLeft {0.3 + idx*0.1}s ease-out;">{item}</div>', unsafe_allow_html=True)
                
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col2:
                # Display prediction with animated result
                if prediction == 1:
                    st.markdown('<div class="survived-card">', unsafe_allow_html=True)
                    st.markdown("## 🎉 VICTORY!")
                    st.markdown(f"### ✅ YOU SURVIVED")
                    st.markdown(f"**Probability:** {prediction_proba[1]*100:.1f}%")
                    st.markdown('<div class="emoji-large">🎊</div>', unsafe_allow_html=True)
                    st.markdown('</div>', unsafe_allow_html=True)
                    
                    # Celebration effects
                    st.balloons()
                    
                else:
                    st.markdown('<div class="not-survived-card">', unsafe_allow_html=True)
                    st.markdown("## 😔 TRAGEDY")
                    st.markdown(f"### ❌ DID NOT SURVIVE")
                    st.markdown(f"**Probability:** {prediction_proba[0]*100:.1f}%")
                    st.markdown('<div class="emoji-large">💀</div>', unsafe_allow_html=True)
                    st.markdown('</div>', unsafe_allow_html=True)
                
                # Probability gauge with animation
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.markdown("### 📊 Survival Probability")
                
                fig_prob = go.Figure()
                
                fig_prob.add_trace(go.Indicator(
                    mode="gauge+number+delta",
                    value=prediction_proba[1]*100,
                    title={'text': "Survival Chance", 'font': {'size': 20}},
                    delta={'reference': 38.4, 'font': {'size': 15}},
                    domain={'x': [0, 1], 'y': [0, 1]},
                    gauge={
                        'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                        'bar': {'color': "#10B981" if prediction == 1 else "#EF4444", 'thickness': 0.3},
                        'bgcolor': "white",
                        'borderwidth': 2,
                        'bordercolor': "gray",
                        'steps': [
                            {'range': [0, 30], 'color': '#FEE2E2'},
                            {'range': [30, 70], 'color': '#FEF3C7'},
                            {'range': [70, 100], 'color': '#D1FAE5'}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': 50
                        }
                    }
                ))
                
                fig_prob.update_layout(
                    height=300,
                    paper_bgcolor='rgba(0,0,0,0)',
                    font={'color': "darkblue", 'family': "Arial"}
                )
                
                st.plotly_chart(fig_prob, use_container_width=True)
                
                # Confidence level with animations
                confidence = max(prediction_proba)
                if confidence > 0.8:
                    st.success("**🎯 High confidence prediction** - Strong historical patterns")
                elif confidence > 0.6:
                    st.info("**📈 Moderate confidence prediction** - Mixed historical evidence")
                else:
                    st.warning("**⚠️ Low confidence prediction** - Unusual passenger profile")
                
                st.markdown('</div>', unsafe_allow_html=True)
            
            # Feature importance with animation
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown("### 🔍 What Influenced This Prediction?")
            
            # Get feature importance
            importance_df = pd.DataFrame({
                'Feature': ['Passenger Class', 'Gender', 'Age', 'Family Status', 
                          'Title', 'Age × Class', 'Cabin', 'Age Group'],
                'Importance': model.feature_importances_
            }).sort_values('Importance', ascending=True)
            
            fig_importance = go.Figure()
            fig_importance.add_trace(go.Bar(
                x=importance_df['Importance'],
                y=importance_df['Feature'],
                orientation='h',
                marker_color=['#3B82F6', '#10B981', '#8B5CF6', '#F59E0B', '#EF4444', '#EC4899', '#6366F1', '#059669'],
                marker_line_color='white',
                marker_line_width=1
            ))
            
            fig_importance.update_layout(
                title="Feature Importance in Prediction",
                xaxis_title="Importance Score",
                yaxis_title="Feature",
                height=400,
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)'
            )
            
            st.plotly_chart(fig_importance, use_container_width=True)
            
            # Explanation with animations
            st.markdown("### 📝 Prediction Analysis")
            
            analysis_items = []
            if sex == 'female':
                analysis_items.append("✅ **Gender advantage** - Women had 3.9x higher survival rate")
            else:
                analysis_items.append("⚠️ **Gender disadvantage** - Men had significantly lower survival chances")
            
            if pclass == 1:
                analysis_items.append("✅ **First class privilege** - Better location and priority access")
            elif pclass == 2:
                analysis_items.append("📊 **Middle class** - Moderate survival chances")
            else:
                analysis_items.append("⚠️ **Third class challenge** - Poor deck location and access")
            
            if age < 12:
                analysis_items.append("✅ **Child priority** - Children were evacuated first")
            elif age < 18:
                analysis_items.append("📊 **Teenager** - Moderate survival chances")
            elif age < 60:
                analysis_items.append("📊 **Adult** - Standard survival chances")
            else:
                analysis_items.append("⚠️ **Senior** - Lower mobility affected chances")
            
            if has_family_bool == 1:
                analysis_items.append("🤔 **Family dynamics** - Could help or hinder depending on situation")
            else:
                analysis_items.append("⚡ **Alone advantage** - Faster decision making in some cases")
            
            for idx, item in enumerate(analysis_items):
                st.markdown(f'<div style="animation: slideInLeft {0.3 + idx*0.1}s ease-out;">{item}</div>', unsafe_allow_html=True)
            
            st.markdown('</div>', unsafe_allow_html=True)
    
    # Training status with animation
    if 'model' not in st.session_state:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### 🚀 Ready to Predict?")
        
        steps_html = """
        <div style="text-align: center; padding: 2rem;">
            <div style="display: flex; justify-content: center; gap: 2rem; margin-bottom: 2rem;">
                <div style="text-align: center; animation: floating 3s ease-in-out infinite;">
                    <div style="font-size: 3rem;">1️⃣</div>
                    <div style="font-weight: bold; color: #3B82F6;">Enter Details</div>
                    <div style="font-size: 0.9rem; color: #6B7280;">Fill passenger info</div>
                </div>
                <div style="text-align: center; animation: floating 3s ease-in-out infinite; animation-delay: 0.2s;">
                    <div style="font-size: 3rem;">2️⃣</div>
                    <div style="font-weight: bold; color: #10B981;">Train AI</div>
                    <div style="font-size: 0.9rem; color: #6B7280;">Click Train Model</div>
                </div>
                <div style="text-align: center; animation: floating 3s ease-in-out infinite; animation-delay: 0.4s;">
                    <div style="font-size: 3rem;">3️⃣</div>
                    <div style="font-weight: bold; color: #8B5CF6;">Get Prediction</div>
                    <div style="font-size: 0.9rem; color: #6B7280;">Click Predict</div>
                </div>
            </div>
            <div style="animation: pulseSuccess 2s infinite;">
                <div style="font-size: 1.2rem; color: #3B82F6; font-weight: bold;">The AI will analyze:</div>
                <div style="display: flex; justify-content: center; gap: 1rem; margin-top: 1rem;">
                    <span style="background: linear-gradient(90deg, #3B82F6, #10B981); padding: 8px 16px; border-radius: 20px; color: white;">Class & Gender</span>
                    <span style="background: linear-gradient(90deg, #8B5CF6, #EC4899); padding: 8px 16px; border-radius: 20px; color: white;">Age & Family</span>
                    <span style="background: linear-gradient(90deg, #F59E0B, #EF4444); padding: 8px 16px; border-radius: 20px; color: white;">Historical Patterns</span>
                </div>
            </div>
        </div>
        """
        st.markdown(steps_html, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

# Footer with animations
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #6B7280; padding: 3rem;">
    <div style="font-size: 1.5rem; margin-bottom: 1rem; animation: titleGlow 3s infinite alternate;">
        🚢 <b style="background: linear-gradient(90deg, #1E3A8A, #3B82F6); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">Titanic Survival Predictor</b> 🚢
    </div>
    <div style="display: flex; justify-content: center; gap: 2rem; margin-bottom: 1rem;">
        <div style="animation: floating 3s ease-in-out infinite;">🤖 AI-Powered</div>
        <div style="animation: floating 3s ease-in-out infinite; animation-delay: 0.5s;">📊 Data-Driven</div>
        <div style="animation: floating 3s ease-in-out infinite; animation-delay: 1s;">🎯 Accurate</div>
    </div>
    <div style="font-size: 0.9rem;">
        Trained on {:,} passenger records | Random Forest Algorithm | Historical Accuracy: {:.1f}%
    </div>
</div>
""".format(len(df), st.session_state.model_accuracy if 'model' in st.session_state else 0.0), unsafe_allow_html=True)

# Add some floating elements
st.markdown("""
<style>
    .floating-element {
        position: fixed;
        width: 50px;
        height: 50px;
        background: linear-gradient(45deg, #3B82F6, #10B981);
        border-radius: 50%;
        opacity: 0.1;
        z-index: -1;
        animation: floating 10s ease-in-out infinite;
    }
</style>
<div class="floating-element" style="top: 10%; left: 5%; animation-delay: 0s;"></div>
<div class="floating-element" style="top: 20%; right: 10%; animation-delay: 2s;"></div>
<div class="floating-element" style="bottom: 30%; left: 15%; animation-delay: 4s;"></div>
<div class="floating-element" style="bottom: 20%; right: 5%; animation-delay: 6s;"></div>
<div class="floating-element" style="top: 40%; left: 20%; animation-delay: 8s;"></div>
</div>
""", unsafe_allow_html=True)