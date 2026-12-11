
import json
import streamlit as st
import tensorflow as tf
import numpy as np
import cv2

from PIL import Image
import requests

from auth_backend import (
    authenticate_user,
    create_user,
    initialize_database
)

def get_disease_explanation(disease_name):
    prompt = f"""
    You are a plant disease information assistant.

    Explain the following plant disease: {disease_name}

    Include:
    1. Short explanation
    2. Common symptoms
    3. Possible causes
    4. General prevention methods
    5. Plant care suggestions

    Keep the language simple and easy to understand.
    Do not claim that the prediction is confirmed.
    """

    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "llama3.1",
                "prompt": prompt,
                "stream": False
            },
            timeout=180
        )

        response.raise_for_status()
        return response.json()["response"]

    except requests.exceptions.RequestException as e:
        return f"Could not connect to local AI: {e}"



# --------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌱",
    layout="centered"
)


# --------------------------------
# 2. LOGIN AND ACCOUNT PAGES
# --------------------------------

def show_auth_page():
    st.markdown(
        """
        <style>
        [data-testid="stAppViewContainer"] {
            background: linear-gradient(135deg, #edf7ef 0%, #ffffff 55%, #e8f4ea 100%);
        }
        [data-testid="stHeader"] {
            background: transparent;
        }
        .auth-card {
            max-width: 520px;
            margin: 3rem auto 1rem auto;
            padding: 2rem;
            background: rgba(255, 255, 255, 0.96);
            border: 1px solid #dce9df;
            border-radius: 18px;
            box-shadow: 0 12px 36px rgba(36, 94, 51, 0.12);
        }
        </style>
        """,
        unsafe_allow_html=True
    )

    st.markdown('<div class="auth-card">', unsafe_allow_html=True)
    st.markdown("## 🌱 Plant Health")
    st.write("Sign in to continue to the plant disease assistant.")

    sign_in_tab, create_account_tab = st.tabs(
        ["Sign in", "Create account"]
    )

    with sign_in_tab:
        email = st.text_input(
            "Email",
            key="login_email",
            placeholder="name@example.com"
        )
        password = st.text_input(
            "Password",
            type="password",
            key="login_password"
        )

        if st.button("Sign in", use_container_width=True, type="primary"):
            account = authenticate_user(email, password)

            if account is not None:
                st.session_state.authenticated = True
                st.session_state.user_email = account["email"]
                st.session_state.user_name = account["name"]
                st.success("Signed in successfully.")
                st.rerun()
            else:
                st.error("Incorrect email or password.")

    with create_account_tab:
        name = st.text_input(
            "Full name",
            key="signup_name",
            placeholder="Your name"
        )
        email = st.text_input(
            "Email",
            key="signup_email",
            placeholder="name@example.com"
        )
        password = st.text_input(
            "Password",
            type="password",
            key="signup_password",
            help="Use at least 8 characters."
        )
        confirm_password = st.text_input(
            "Confirm password",
            type="password",
            key="signup_confirm_password"
        )

        if st.button("Create account", use_container_width=True):
            normalized_email = email.strip().lower()

            if not name.strip():
                st.warning("Please enter your full name.")
            elif "@" not in normalized_email or "." not in normalized_email:
                st.warning("Please enter a valid email address.")
            elif len(password) < 8:
                st.warning("Password must be at least 8 characters.")
            elif password != confirm_password:
                st.error("Passwords do not match.")
            else:
                created, message = create_user(
                    name,
                    normalized_email,
                    password
                )

                if created:
                    st.success(message)
                else:
                    st.error(message)

    st.markdown('</div>', unsafe_allow_html=True)


if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

initialize_database()

if not st.session_state.authenticated:
    show_auth_page()
    st.stop()


# --------------------------------
# 3. LOAD CLASS NAMES
# --------------------------------

with open("class_names.json", "r") as f:
    class_names = json.load(f)


# --------------------------------
# 3. LOAD MODEL
# --------------------------------

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "plant_disease_model.keras"
    )


# --------------------------------
# 4. GRAD-CAM FUNCTION
# --------------------------------

def make_gradcam(model, img_array, class_index):

    base_model = model.get_layer(
        "mobilenetv2_1.00_224"
    )

    conv_layer = base_model.get_layer("out_relu")

    # Create a model that returns convolutional
    # features and MobileNetV2 output.
    feature_model = tf.keras.Model(
        inputs=base_model.input,
        outputs=[
            conv_layer.output,
            base_model.output
        ]
    )

    # Find the MobileNetV2 position in the main model.
    base_index = model.layers.index(base_model)

    with tf.GradientTape() as tape:

        conv_outputs, base_output = feature_model(
            img_array, training=False
        )

        # Pass features through the remaining
        # classification layers.
        x = base_output

        for layer in model.layers[base_index + 1:]:
            x = layer(x, training=False)

        loss = x[:, class_index]

    grads = tape.gradient(loss, conv_outputs)

    if grads is None:
        raise ValueError(
            "Grad-CAM gradients could not be calculated."
        )

    pooled_grads = tf.reduce_mean(
        grads, axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(
        conv_outputs * pooled_grads,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap / (
        tf.reduce_max(heatmap) + 1e-8
    )

    return heatmap.numpy()


# --------------------------------
# 5. APPLICATION TITLE
# --------------------------------

with st.sidebar:
    st.markdown("### Account")
    st.write(st.session_state.get("user_name", "Plant Health User"))
    st.caption(st.session_state.get("user_email", ""))
    if st.button("Sign out", use_container_width=True):
        st.session_state.authenticated = False
        st.session_state.user_email = ""
        st.session_state.user_name = ""
        st.rerun()

st.markdown("""
<style>
.stApp {
    background: linear-gradient(180deg, #f7faf7 0%, #eef5ef 100%);
    color: #1e3527;
}

[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 1px solid #dfe9e1;
}

[data-testid="stFileUploader"] {
    background: #ffffff;
    border: 2px dashed #86b399;
    border-radius: 18px;
    padding: 18px;
}

[data-testid="stFileUploader"] section {
    background: #ffffff;
}

.hero {
    text-align: center;
    padding: 30px 24px 26px;
    margin: 8px 0 20px;
    background: linear-gradient(135deg, #ffffff 0%, #edf7ef 100%);
    border: 1px solid #dbe9df;
    border-radius: 22px;
    box-shadow: 0 10px 30px rgba(44, 109, 70, 0.08);
}

.hero h1 {
    color: #1e6842;
    font-size: 42px;
    margin: 0 0 8px;
    letter-spacing: -0.5px;
}

.hero p {
    color: #587061;
    max-width: 620px;
    margin: 0 auto;
    font-size: 17px;
    line-height: 1.55;
}

.section-card {
    background: #ffffff;
    border: 1px solid #dde8df;
    border-radius: 18px;
    padding: 22px;
    margin: 14px 0;
    box-shadow: 0 7px 22px rgba(44, 109, 70, 0.07);
}

.section-card h3 {
    color: #245d3a;
    margin-top: 0;
}

.upload-card {
    background: linear-gradient(180deg, #ffffff 0%, #f6faf7 100%);
    border: 1px solid #dbe8df;
    border-radius: 18px;
    padding: 22px;
    margin: 16px 0;
}

div.stButton > button {
    background-color: #26734d;
    color: white;
    border-radius: 11px;
    border: none;
    padding: 10px 22px;
    font-weight: 600;
}

div.stButton > button:hover {
    background-color: #185c3b;
    color: white;
    border: none;
}

.metric-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
    margin: 16px 0;
}

.metric-card {
    background: #ffffff;
    border: 1px solid #dbe8df;
    border-top: 5px solid #39875a;
    border-radius: 16px;
    padding: 20px;
    box-shadow: 0 8px 24px rgba(44, 109, 70, 0.08);
}

.metric-label {
    color: #718277;
    font-size: 13px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.8px;
}

.metric-value {
    color: #205d3b;
    font-size: 24px;
    font-weight: 750;
    margin-top: 7px;
}

.gradcam-card {
    background: #ffffff;
    border: 1px solid #dde8df;
    border-radius: 18px;
    padding: 18px;
    box-shadow: 0 8px 24px rgba(44, 109, 70, 0.08);
}

.gradcam-card img {
    border-radius: 12px;
}

@media (max-width: 700px) {
    .hero h1 {
        font-size: 32px;
    }
    .metric-grid {
        grid-template-columns: 1fr;
    }
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
    <h1>🌱 Plant Disease Detection</h1>
    <p>AI-powered leaf analysis for faster plant health insights, visual explanations, and practical care guidance.</p>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.subheader("🩺 AI Plant Doctor")
st.write("Ask about plant diseases, symptoms, prevention, or everyday plant care.")

user_question = st.text_input(
    "Ask your plant health question:",
    placeholder="Example: How can I manage potato early blight?"
)

if st.button("Ask AI Plant Doctor", use_container_width=True):

    if user_question.strip():

        with st.spinner("AI Plant Doctor is thinking..."):

            answer = get_disease_explanation(user_question)

        st.markdown("### 🌱 AI Plant Doctor Response")
        st.write(answer)

    else:
        st.warning("Please enter a question first.")
st.markdown('</div>', unsafe_allow_html=True)

st.markdown("""
<div class="upload-card">
    <h3>📷 Analyze a Leaf</h3>
    <p>Upload a clear JPG, JPEG, or PNG image for plant disease prediction.</p>
</div>
""", unsafe_allow_html=True)


# --------------------------------
# 6. LOAD MODEL AND UPLOAD IMAGE
# --------------------------------

try:

    model = load_model()

    if len(class_names) != model.output_shape[-1]:
        raise ValueError(
            "Number of class names does not match model outputs."
        )

    st.success(
        "Disease detection model loaded successfully!"
    )

    uploaded_file = st.file_uploader(
        "Choose a leaf image",
        type=["jpg", "jpeg", "png"]
    )

    # --------------------------------
    # 7. IMAGE PROCESSING
    # --------------------------------

    if uploaded_file is not None:

        image = Image.open(
            uploaded_file
        ).convert("RGB")

        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("### 🖼️ Uploaded Leaf")
        st.image(
            image,
            caption="Uploaded Leaf Image",
            use_container_width=True
        )
        st.markdown('</div>', unsafe_allow_html=True)

        resized_image = image.resize((224, 224))

        image_array = np.array(
            resized_image,
            dtype=np.float32
        )

        image_array = (
            tf.keras.applications.mobilenet_v2
            .preprocess_input(image_array)
        )

        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        # --------------------------------
        # 8. DISEASE PREDICTION
        # --------------------------------

        predictions = model.predict(
            image_array,
            verbose=0
        )

        predicted_index = int(
            np.argmax(predictions[0])
        )

        disease_name = class_names[predicted_index]

        confidence = (
            float(predictions[0][predicted_index]) * 100
        )

        # --------------------------------
        # 9. GRAD-CAM VISUALIZATION
        # --------------------------------

        st.markdown('<div class="gradcam-card">', unsafe_allow_html=True)
        st.subheader("🔍 Grad-CAM Disease Visualization")
        st.write("Compare the original leaf with the model's attention heatmap.")

        heatmap = make_gradcam(
            model,
            image_array,
            predicted_index
        )

        heatmap = cv2.resize(
            heatmap,
            (image.width, image.height)
        )

        heatmap = np.uint8(
            255 * heatmap
        )

        heatmap_color = cv2.applyColorMap(
            heatmap,
            cv2.COLORMAP_JET
        )

        heatmap_color = cv2.cvtColor(
            heatmap_color,
            cv2.COLOR_BGR2RGB
        )

        original_image = np.array(image)

        overlay = cv2.addWeighted(
            original_image,
            0.6,
            heatmap_color,
            0.4,
            0
        )

        col1, col2 = st.columns(2)

        with col1:
            st.image(
                original_image,
                caption="Original Leaf",
                use_container_width=True
            )

        with col2:
            st.image(
                overlay,
                caption="Grad-CAM Heatmap",
                use_container_width=True
            )
        st.markdown('</div>', unsafe_allow_html=True)

        # --------------------------------
        # 10. PREDICTION RESULT
        # --------------------------------

        st.markdown("## Prediction Result")

        st.markdown(
            f"""
            <div class="metric-grid">
                <div class="metric-card">
                    <div class="metric-label">Predicted Category</div>
                    <div class="metric-value">{disease_name}</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">Confidence</div>
                    <div class="metric-value">{confidence:.2f}%</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        # --------------------------------
        # AI-POWERED DISEASE EXPLANATION
        # --------------------------------

        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("🤖 Local AI Disease Assistant")
        st.caption("Powered locally by Ollama with Llama 3.1")

        if st.button("Generate AI Disease Explanation", use_container_width=True):

            with st.spinner("Llama AI is analyzing disease information..."):

                explanation = get_disease_explanation(
                    disease_name
                )

            st.markdown("### 🌿 AI Explanation")
            st.write(explanation)
        st.markdown('</div>', unsafe_allow_html=True)


        # --------------------------------
        # 11. DISEASE INFORMATION
        # --------------------------------

        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("🌿 Disease Information & Solutions")

        if "healthy" in disease_name.lower():

            st.success(
                "Your leaf is classified as Healthy!"
            )

            st.write(
                "Maintain proper watering, sunlight "
                "and regular plant care."
            )

        elif (
            "potato" in disease_name.lower()
            and "early_blight" in disease_name.lower()
        ):

            st.warning(
                "Possible Potato Early Blight detected."
            )

            st.write(
                "**Symptoms:** Brown spots with concentric "
                "rings, sometimes surrounded by yellow areas."
            )

            st.write("**Management suggestions:**")

            st.write(
                "- Remove infected fallen leaves and plant debris."
            )
            st.write("- Avoid overhead watering.")
            st.write(
                "- Maintain proper spacing between plants."
            )
            st.write(
                "- Ask a local agricultural expert about suitable treatment."
            )

            st.write("**Prevention:**")

            st.write(
                "- Rotate crops with non-host crops."
            )
            st.write(
                "- Use healthy, disease-free seed potatoes."
            )
            st.write(
                "- Monitor leaves regularly."
            )

        else:

            st.warning(
                "Possible plant disease detected."
            )

            st.write(
                "Follow general plant hygiene "
                "and prevention practices."
            )

        st.info(
            "This prediction is based on PlantVillage categories. "
            "Results may differ for real-world leaf images."
        )
        st.markdown('</div>', unsafe_allow_html=True)

except Exception as e:

    st.error(
        f"Error loading or using the model: {e}"
    )
