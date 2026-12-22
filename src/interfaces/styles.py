import streamlit as st


def inject_premium_styles():
    """Injects high-quality CSS styling to create a sleek, modern, glassmorphic dark interface."""
    
    premium_css = """
    <style>
    /* Import Premium Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&family=Inter:wght@300;400;500;600&display=swap');
    
    /* Main container and font styles */
    .stApp {
        font-family: 'Inter', sans-serif;
        background-color: #0d0f14;
        color: #e2e8f0;
    }
    
    h1, h2, h3, .title-text {
        font-family: 'Outfit', sans-serif !important;
        font-weight: 700 !important;
        background: linear-gradient(135deg, #00f2fe 0%, #4facfe 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    /* Glassmorphic Container styling */
    .glass-card {
        background: rgba(30, 41, 59, 0.45);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    
    .glass-card:hover {
        transform: translateY(-2px);
        border-color: rgba(0, 242, 254, 0.3);
    }
    
    /* Chat Answer box and citation badges */
    .answer-box {
        background: rgba(15, 23, 42, 0.6);
        border-left: 5px solid #00f2fe;
        padding: 20px;
        border-radius: 12px;
        margin-top: 15px;
        box-shadow: inset 0 2px 4px rgba(0, 0, 0, 0.5);
    }
    
    .source-badge {
        display: inline-block;
        padding: 4px 10px;
        background: rgba(79, 172, 254, 0.15);
        color: #60a5fa;
        border: 1px solid rgba(79, 172, 254, 0.3);
        border-radius: 20px;
        font-size: 0.8rem;
        margin-right: 8px;
        margin-bottom: 8px;
        font-weight: 500;
    }
    
    /* Interactive Flashcard widget styling */
    .flashcard-wrapper {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 30px;
        min-height: 200px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        text-align: center;
        cursor: pointer;
        box-shadow: 0 10px 25px rgba(0, 0, 0, 0.4);
        position: relative;
        overflow: hidden;
        transition: box-shadow 0.3s ease, transform 0.3s ease;
    }
    
    .flashcard-wrapper:hover {
        transform: scale(1.02);
        box-shadow: 0 15px 35px rgba(0, 242, 254, 0.2);
        border-color: rgba(0, 242, 254, 0.4);
    }
    
    .flashcard-side-label {
        position: absolute;
        top: 12px;
        right: 16px;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1.5px;
    }
    
    .flashcard-content {
        font-size: 1.25rem;
        font-weight: 500;
        line-height: 1.6;
        color: #f8fafc;
    }
    
    /* Elegant standard tabs customization */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        background-color: rgba(15, 23, 42, 0.3);
        padding: 8px;
        border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    .stTabs [data-baseweb="tab"] {
        font-family: 'Outfit', sans-serif;
        font-weight: 600;
        padding: 10px 20px;
        border-radius: 8px;
        color: #94a3b8;
        background-color: transparent;
        transition: all 0.3s ease;
    }
    
    .stTabs [aria-selected="true"] {
        color: #00f2fe !important;
        background-color: rgba(0, 242, 254, 0.1) !important;
    }
    
    /* Stat grid display */
    .stat-container {
        display: flex;
        justify-content: space-between;
        margin-top: 15px;
        gap: 15px;
    }
    
    .stat-box {
        flex: 1;
        background: rgba(30, 41, 59, 0.25);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 16px;
        text-align: center;
    }
    
    .stat-val {
        font-size: 1.8rem;
        font-weight: 700;
        color: #00f2fe;
        margin-bottom: 4px;
        font-family: 'Outfit', sans-serif;
    }
    
    .stat-label {
        font-size: 0.8rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    /* Custom button enhancements */
    .stButton>button {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%) !important;
        color: #0f172a !important;
        font-family: 'Outfit', sans-serif !important;
        font-weight: 700 !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 10px 24px !important;
        box-shadow: 0 4px 15px rgba(0, 242, 254, 0.3) !important;
        transition: all 0.2s ease !important;
    }
    
    .stButton>button:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 6px 20px rgba(0, 242, 254, 0.5) !important;
    }
    
    /* Footer styles */
    .premium-footer {
        text-align: center;
        margin-top: 50px;
        padding: 20px;
        border-top: 1px solid rgba(255, 255, 255, 0.05);
        font-size: 0.8rem;
        color: #475569;
    }
    </style>
    """
    st.markdown(premium_css, unsafe_allow_value=True, unsafe_allow_html=True)
