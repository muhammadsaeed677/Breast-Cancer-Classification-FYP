import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt
import seaborn as sns

# Set page config
st.set_page_config(
    page_title="Breast Cancer AI Detection",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS with enhanced styling
st.markdown("""
<style>
    /* Main container */
    .main {
        background-color: #f8f9fa;
    }
    
    /* Sidebar */
    .sidebar .sidebar-content {
        background-color: #ffffff;
        box-shadow: 2px 0 10px rgba(0,0,0,0.1);
    }
    
    /* Radio buttons */
    .stRadio > div {
        flex-direction: row;
        gap: 15px;
    }
    .stRadio > label {
        font-weight: 600;
        color: #2c3e50;
    }
    
    /* File uploader */
    .stFileUploader {
        border: 2px dashed #4e73df;
        border-radius: 10px;
        padding: 20px;
        background-color: rgba(78, 115, 223, 0.05);
    }
    
    /* Prediction boxes */
    .prediction-box {
        border-radius: 10px;
        padding: 25px;
        margin: 20px 0;
        background: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        border-left: 5px solid;
    }
    .benign-box {
        border-color: #1cc88a;
        background-color: rgba(28, 200, 138, 0.05);
    }
    .malignant-box {
        border-color: #e74a3b;
        background-color: rgba(231, 74, 59, 0.05);
    }
    .normal-box {
        border-color: #36b9cc;
        background-color: rgba(54, 185, 204, 0.05);
    }
    
    /* Progress bars */
    .stProgress > div > div > div {
        background-color: #4e73df;
    }
    
    /* Confidence bars */
    .confidence-bar {
        margin: 15px 0;
        padding: 10px;
        background: white;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    
    /* Headers */
    h1 {
        color: #2c3e50;
        border-bottom: 2px solid #4e73df;
        padding-bottom: 10px;
    }
    
    /* Footer */
    .footer {
        font-size: 0.8rem;
        text-align: center;
        margin-top: 30px;
        color: #7a7a7a;
    }
</style>
""", unsafe_allow_html=True)

# Load models with caching
@st.cache_resource
def load_model(model_name):
    if model_name == "DenseNet121":
        return tf.keras.models.load_model('model.keras')
    else:
        return tf.keras.models.load_model('model1.keras')

# Sidebar configuration
with st.sidebar:
    
    st.markdown("<h2 style='color: #2c3e50;'>Configuration</h2>", unsafe_allow_html=True)
    
    model_type = st.radio(
        "**Select AI Model:**",
        ("DenseNet121", "ResNet101"),
        index=0,
        help="Choose between DenseNet121 (default) or ResNet101 architecture"
    )
    
    st.markdown("---")
    st.markdown("""
    ### How to Use:
    1. Upload a breast ultrasound image
    2. The selected AI model will analyze it
    3. Review the prediction results
    
    """)
    
    st.markdown("---")
    st.markdown("""
    ### About the Models:
    - **DenseNet121**: Default selection
    - **ResNet101**: Alternative architecture for comparison
    """)

# Main content
st.title("🩺 Breast Cancer AI Detection System")
st.markdown("Using deep learning to classify breast ultrasound images from the BUSI dataset")

# File upload section
uploaded_file = st.file_uploader(
    "Upload a breast ultrasound image (PNG/JPG format):",
    type=["png", "jpg", "jpeg"],
    help="Supported formats: PNG, JPG, JPEG"
)

if uploaded_file is not None:
    cols = st.columns([1, 2])
    
    with cols[0]:
        st.markdown("### Uploaded Image")
        img = Image.open(uploaded_file)
        st.image(img, caption="Original Image", use_column_width=True)
        
        # Image stats
        st.markdown("**Image Details:**")
        st.write(f"Dimensions: {img.size[0]} x {img.size[1]}")
        st.write(f"Format: {img.format}")
    
    with cols[1]:
        st.markdown("### AI Analysis")
        
        with st.spinner(f"🔍 Loading {model_type} model..."):
            model = load_model(model_type)
            
            # Preprocess image
            img_processed = img.resize((256, 256))
            x = image.img_to_array(img_processed)
            x = np.expand_dims(x, axis=0)
            x = x / 255.0  # Normalize
            
            # Make prediction
            preds = model.predict(x)
            class_names = ['Benign', 'Malignant', 'Normal']
            confidence = {class_names[i]: float(preds[0][i]) for i in range(3)}
            top_pred = class_names[np.argmax(preds)]
            
        # Display results with enhanced styling
        st.success("Analysis complete!")
        
        # Confidence bars with improved visualization
        st.markdown("#### Confidence Levels")
        for class_name, conf in confidence.items():
            col1, col2 = st.columns([2, 5])
            with col1:
                st.markdown(f"**{class_name}**")
            with col2:
                st.progress(conf, text=f"{conf*100:.1f}%")
        
        # Dynamic prediction box with color coding
        if top_pred == "Benign":
            pred_class = f"""
            <div class='prediction-box benign-box'>
                <h3 style='color: #1cc88a;'>Prediction: Benign</h3>
                <p>Confidence: <strong>{confidence['Benign']*100:.1f}%</strong></p>
                <p>Model used: <strong>{model_type}</strong></p>
            </div>
            """
        elif top_pred == "Malignant":
            pred_class = f"""
            <div class='prediction-box malignant-box'>
                <h3 style='color: #e74a3b;'>Prediction: Malignant</h3>
                <p>Confidence: <strong>{confidence['Malignant']*100:.1f}%</strong></p>
                <p>Model used: <strong>{model_type}</strong></p>
                <div style='background-color: #f8d7da; padding: 10px; border-radius: 5px; margin-top: 10px;'>
                    <p style='color: #721c24;'>Note: This result suggests potential malignancy. Please consult a specialist immediately.</p>
                </div>
            </div>
            """
        else:
            pred_class = f"""
            <div class='prediction-box normal-box'>
                <h3 style='color: #36b9cc;'>Prediction: Normal</h3>
                <p>Confidence: <strong>{confidence['Normal']*100:.1f}%</strong></p>
                <p>Model used: <strong>{model_type}</strong></p>
            </div>
            """
        
        st.markdown(pred_class, unsafe_allow_html=True)
        
        # Visualization
        st.markdown("#### Confidence Distribution")
        fig, ax = plt.subplots(figsize=(8, 3))
        sns.barplot(
            x=list(confidence.keys()),
            y=list(confidence.values()),
            palette=["#1cc88a", "#e74a3b", "#36b9cc"]
        )
        ax.set_ylim(0, 1)
        ax.set_ylabel("Confidence Score")
        st.pyplot(fig)

# Information section when no image is uploaded
else:
    st.markdown("""
    <div style='background-color: #f8f9fa; padding: 20px; border-radius: 10px;'>
        <h3 style='color: #2c3e50;'>Welcome to the Breast Cancer AI Detection System</h3>
        <p>This tool uses advanced deep learning models to analyze breast ultrasound images from the BUSI dataset.</p>
        <p>To begin, please upload an image using the button above.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Example images
    st.markdown("### Example Images")
    example_cols = st.columns(3)
    with example_cols[0]:
        st.image("https://prod-images-static.radiopaedia.org/images/24902092/6d1b3e4c8e5d5c5c6a5e5d5c5c6a5e5d_large.jpg", 
                caption="Benign Case", width=200)
    with example_cols[1]:
        st.image("https://prod-images-static.radiopaedia.org/images/24902092/6d1b3e4c8e5d5c5c6a5e5d5c5c6a5e5d_large.jpg", 
                caption="Malignant Case", width=200)
    with example_cols[2]:
        st.image("https://prod-images-static.radiopaedia.org/images/24902092/6d1b3e4c8e5d5c5c6a5e5d5c5c6a5e5d_large.jpg", 
                caption="Normal Tissue", width=200)

# Footer
st.markdown("---")
st.markdown("""
<div class='footer'>
    <p>This AI tool is for research and educational purposes only. Not intended for clinical diagnosis.</p>
    <p>Developed using TensorFlow and Streamlit | BUSI Dataset</p>
</div>
""", unsafe_allow_html=True)