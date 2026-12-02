
import streamlit as st
import joblib
import json
import random
from pathlib import Path

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="MLProBot | AI Conversation Assistant",
    page_icon="🤖",
    layout="centered",
    initial_sidebar_state="collapsed"
)


# ==========================================
# 2. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "mlprobot_pipeline.joblib"
DATA_PATH = BASE_DIR / "data" / "intents.json"

# MLProBot mascot image
BOT_IMAGE = BASE_DIR / "assets" / "mlprobot_mascot.png"


# =====================================================
# 3. LOAD MODEL AND KNOWLEDGE BASE
# =====================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_knowledge_base():
    with open(DATA_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


try:
    mlprobot_pipeline = load_model()
    chatbot_data = load_knowledge_base()

except Exception as error:
    st.error(f"Unable to load MLProBot: {error}")
    st.stop()


# Check mascot image
if not BOT_IMAGE.exists():
    st.warning(
        "MLProBot mascot image was not found. "
        "Please check the assets folder."
    )


# =====================================================
# 4. CHATBOT RESPONSE ENGINE
# =====================================================

def mlprobot_response(user_message):

    predicted_intent = mlprobot_pipeline.predict(
        [user_message]
    )[0]

    intent_data = next(
        (
            item for item in chatbot_data["intents"]
            if item["tag"] == predicted_intent
        ),
        None
    )

    if intent_data is None:
        return {
            "response": "I'm sorry, I couldn't understand that.",
            "followup": None
        }

    responses = intent_data.get("responses", [])

    if not responses:
        return {
            "response": (
                "I'm sorry, I don't have a response for that yet."
            ),
            "followup": None
        }

    response = random.choice(responses)

    followups = intent_data.get("followups", [])

    followup = random.choice(followups) if followups else None

    return {
        "response": response,
        "followup": followup
    }


# =====================================================
# 5. PROFESSIONAL INTERFACE DESIGN
# =====================================================

st.markdown("""
<style>

/* =========================================
   GLOBAL PAGE DESIGN
========================================= */

html,
body,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
.stApp {
    background-color: #0B1120 !important;
    color: #F8FAFC !important;
}

header[data-testid="stHeader"] {
    background-color: #0B1120 !important;
}

[data-testid="stMain"] {
    background-color: #0B1120 !important;
}

.main .block-container {
    max-width: 850px;
    padding-top: 1.5rem;
    padding-bottom: 7rem;
}


/* =========================================
   HIDE UNNECESSARY STREAMLIT ELEMENTS
========================================= */

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}


/* =========================================
   BRAND HEADER
========================================= */

.bot-header {
    text-align: center;
    padding: 20px 10px 30px 10px;
}

.bot-header h1 {
    font-size: 42px;
    font-weight: 800;
    letter-spacing: -1px;
    color: #A5B4FC !important;
    margin: 0 0 12px 0;
}

.bot-header p {
    color: #CBD5E1 !important;
    font-size: 16px;
    margin-bottom: 8px;
}

.bot-header p:last-child {
    color: #94A3B8 !important;
    font-size: 14px;
}


/* =========================================
   MASCOT IMAGE
========================================= */

[data-testid="stImage"] {
    display: flex;
    justify-content: center;
}

[data-testid="stImage"] img {
    object-fit: contain;
}


/* =========================================
   CLEAR CONVERSATION BUTTON
========================================= */

.stButton {
    display: flex;
    justify-content: flex-end;
    margin-bottom: 15px;
}

.stButton button {
    background-color: #172238 !important;
    color: #CBD5E1 !important;
    border: 1px solid #334155 !important;
    border-radius: 10px !important;
    padding: 7px 15px !important;
    transition: all 0.2s ease;
}

.stButton button:hover {
    background-color: #263650 !important;
    color: #FFFFFF !important;
    border-color: #818CF8 !important;
}


/* =========================================
   CHAT MESSAGE CONTAINERS
========================================= */

[data-testid="stChatMessage"] {
    background-color: #172238 !important;
    border: 1px solid #293B58 !important;
    border-radius: 15px !important;
    padding: 14px 16px !important;
    margin-bottom: 14px !important;
    gap: 12px !important;
}

/* Chat message text */

[data-testid="stChatMessage"] p {
    color: #F1F5F9 !important;
    font-size: 15px !important;
    line-height: 1.7 !important;
}


/* =========================================
   CHAT AVATAR SIZE
========================================= */

[data-testid="stChatMessage"] [data-testid="stChatMessageAvatar"] {
    width: 40px !important;
    height: 40px !important;
    min-width: 40px !important;
    min-height: 40px !important;
    border-radius: 50% !important;
    overflow: hidden !important;
}

[data-testid="stChatMessage"] [data-testid="stChatMessageAvatar"] img {
    width: 40px !important;
    height: 40px !important;
    object-fit: cover !important;
    border-radius: 50% !important;
}


/* =========================================
   USER MESSAGE APPEARANCE
========================================= */

[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-user"]
) {
    background-color: #202D45 !important;
    border-color: #475569 !important;
}


/* =========================================
   ASSISTANT MESSAGE APPEARANCE
========================================= */

[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-assistant"]
) {
    background-color: #172238 !important;
    border-color: #334155 !important;
}


/* =========================================
   FULL-WIDTH BOTTOM INPUT AREA
========================================= */

[data-testid="stBottom"] {
    background-color: #0B1120 !important;
    width: 100% !important;
}

[data-testid="stBottom"] > div {
    background-color: #0B1120 !important;
}

[data-testid="stBottomBlockContainer"] {
    background-color: #0B1120 !important;
    max-width: 850px !important;
    padding-top: 12px !important;
    padding-bottom: 20px !important;
}


/* =========================================
   CHAT INPUT - OUTER CONTAINER
========================================= */

[data-testid="stChatInput"] {
    background-color: #172238 !important;
    border: 1px solid #475569 !important;
    border-radius: 15px !important;
    overflow: hidden !important;
    box-shadow: none !important;
}

/* Input internal wrappers */

[data-testid="stChatInput"] > div,
[data-testid="stChatInput"] div[data-baseweb="textarea"],
[data-testid="stChatInput"] div[data-baseweb="base-input"] {
    background-color: #172238 !important;
    border-color: transparent !important;
    box-shadow: none !important;
}

/* Actual typing area */

[data-testid="stChatInput"] textarea {
    background-color: #172238 !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    caret-color: #A5B4FC !important;
    opacity: 1 !important;
    font-size: 15px !important;
}

/* Placeholder */

[data-testid="stChatInput"] textarea::placeholder {
    color: #94A3B8 !important;
    -webkit-text-fill-color: #94A3B8 !important;
    opacity: 1 !important;
}

/* Input focus */

[data-testid="stChatInput"]:focus-within {
    border: 1px solid #818CF8 !important;
    box-shadow: 0 0 0 2px rgba(129, 140, 248, 0.12) !important;
}

/* Send button */

[data-testid="stChatInput"] button {
    background-color: #6366F1 !important;
    border-radius: 9px !important;
}

[data-testid="stChatInput"] button:hover {
    background-color: #4F46E5 !important;
}

[data-testid="stChatInput"] button svg {
    color: #FFFFFF !important;
}


/* =========================================
   RESPONSIVE MOBILE DESIGN
========================================= */

@media screen and (max-width: 640px) {

    .main .block-container {
        padding-left: 12px;
        padding-right: 12px;
    }

    .bot-header {
        padding-top: 15px;
    }

    .bot-header h1 {
        font-size: 34px;
    }

    .bot-header p {
        font-size: 14px;
    }

    [data-testid="stChatMessage"] {
        padding: 11px !important;
    }

    [data-testid="stBottomBlockContainer"] {
        padding-left: 12px !important;
        padding-right: 12px !important;
    }
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# 6. CHATBOT HEADER WITH CENTRED MASCOT
# ==========================================

st.markdown("""
<style>

/* Centre the mascot image */
div[data-testid="stImage"] {
    width: 100% !important;
    display: flex !important;
    justify-content: center !important;
    align-items: center !important;
}

div[data-testid="stImage"] img {
    display: block !important;
    margin: 0 auto !important;
}

/* Centre the chatbot heading */
.bot-header {
    width: 100%;
    text-align: center !important;
    padding: 25px 10px 35px 10px;
}

.bot-header h1 {
    font-size: 42px;
    font-weight: 800;
    color: #A5B4FC;
    text-align: center;
}

.bot-header p {
    color: #CBD5E1;
    text-align: center;
    font-size: 16px;
}

</style>
""", unsafe_allow_html=True)

# Three equal columns place the image in the middle
left, centre, right = st.columns([1, 1, 1])

with centre:
    st.image(
        str(BOT_IMAGE),
        width=220
    )

# Chatbot title and description
st.markdown("""
<div class="bot-header">
    <h1>MLProBot</h1>
    <p>Your intelligent AI conversation companion</p>
    <p>Ask questions. Explore ideas. Learn something new.</p>
</div>
""", unsafe_allow_html=True)

# =====================================================
# 7. INITIALIZE CHAT HISTORY
# =====================================================

if "messages" not in st.session_state:

    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hello! I'm MLProBot. "
                "What would you like to talk about today?"
            )
        }
    ]


# =====================================================
# 8. CLEAR CONVERSATION
# =====================================================

if st.button("🗑️ Clear conversation"):

    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hello again! What would you like to explore?"
            )
        }
    ]

    st.rerun()


# ==========================================
# 9. DISPLAY CHAT HISTORY
# ==========================================

for message in st.session_state.messages:

    if message["role"] == "assistant":
        avatar = str(BOT_IMAGE) if BOT_IMAGE.exists() else "🤖"
    else:
        avatar = "👤"

    with st.chat_message(
        message["role"],
        avatar=avatar
    ):
        st.markdown(message["content"])


# =====================================================
# 10. USER MESSAGE INPUT
# =====================================================

user_message = st.chat_input(
    "Type your message to MLProBot..."
)


# =====================================================
# 11. PROCESS USER MESSAGE
# =====================================================

if user_message:

    # Save user's message

    st.session_state.messages.append({
        "role": "user",
        "content": user_message
    })

    # Display user's message

    with st.chat_message("user", avatar="👤"):
        st.markdown(user_message)

    # Generate chatbot response

    try:
        result = mlprobot_response(user_message)

        assistant_message = result["response"]

        if result["followup"]:
            assistant_message += "\n\n" + result["followup"]

    except Exception as error:
        print(f"MLProBot error: {error}")

        assistant_message = (
            "I'm sorry, something went wrong while processing "
            "your message. Please try again."
        )

    # Display chatbot response

    assistant_avatar = (
        str(BOT_IMAGE) if BOT_IMAGE.exists() else "🤖"
    )

    with st.chat_message(
        "assistant",
        avatar=assistant_avatar
    ):
        st.markdown(assistant_message)

    # Save assistant response

    st.session_state.messages.append({
        "role": "assistant",
        "content": assistant_message
    })
