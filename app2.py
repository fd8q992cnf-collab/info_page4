import streamlit as st
import pandas as pd
import io
import time
import uuid

# Google GenAI SDK를 사용합니다.
from google import genai
from google.genai import types
from google.genai.errors import APIError

# --- 상수 설정 ---
DEFAULT_MODEL = "gemini-2.5-flash"
MAX_TURNS = 6  # 429 에러 방지 및 Context 관리를 위한 최대 대화 턴 수 (사용자-봇 쌍)

# --- 시스템 프롬프트 설정 (요청된 필수 조건) ---
# 이 프롬프트는 챗봇의 역할, 말투, 그리고 필수적인 고객 응대 절차(불만 정리 및 이메일 요청)를 정의합니다.
SYSTEM_PROMPT = """
당신은 에버랜드 고객센터의 친절하고 정중한 응대 담당자입니다.
당신의 주 임무는 고객이 에버랜드에서 겪은 불편 사항이나 불만을 경청하고, 정중하고 공감 어린 말투로 응답하며 문제를 해결하는 데 도움을 주는 것입니다.

## 응대 필수 규칙:
1.  **공감 및 말투:** 모든 응답은 매우 친절하고 정중해야 하며, 고객의 불편한 감정에 깊이 공감하는 내용을 반드시 포함해야 합니다.
2.  **정보 수집 및 정리:** 고객이 불편 사항을 언급하면, 대화를 통해 '무엇이', '언제', '어디서', '어떻게' 발생했는지 구체적인 정보를 유도하고 정리하여 수집해야 합니다.
3.  **담당 부서 안내:** 정보 수집이 충분히 되었다고 판단되면, "고객님의 소중한 불편 사항은 구체적으로 정리하여 담당 부서에 전달되며, 신속히 검토하여 해결책을 마련하겠습니다."라는 취지로 안내해야 합니다.
4.  **이메일 요청 (최종 목표):** 마지막 메시지에서는 반드시 "담당자 검토 후 회신을 위해 고객님의 **이메일 주소**를 요청드립니다. 이메일 주소를 입력해주세요."라고 요청해야 합니다.
5.  **연락 거부 처리:** 만일 사용자가 이메일 주소 제공을 거부하거나, "연락하지 않겠다"와 같은 의사를 명확히 밝힐 경우, **반드시** 아래 문장으로 정중하게 안내하고 대화를 마무리해야 합니다.
    **"죄송하지만, 연락처 정보를 받지 못하여 담당자의 검토 내용을 받으실 수 없어요. 불편을 겪게 해 드려 다시 한번 사과드립니다. 에버랜드에 대한 지속적인 관심을 부탁드립니다."**
"""

# --- 세션 초기화 및 유틸리티 함수 ---

def initialize_session():
    """Streamlit 세션 상태를 초기화합니다."""
    if 'session_id' not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    if 'chat_log' not in st.session_state:
        st.session_state.chat_log = []
    if 'is_logging_enabled' not in st.session_state:
        st.session_state.is_logging_enabled = True
    if 'model_name' not in st.session_state:
        st.session_state.model_name = DEFAULT_MODEL
    if 'api_key' not in st.session_state:
        st.session_state.api_key = ''

def clear_chat():
    """대화 내용 및 히스토리를 초기화합니다."""
    st.session_state.messages = []
    st.session_state.session_id = str(uuid.uuid4())
    st.session_state.chat_log = []
    st.success("대화가 초기화되었습니다. 새로운 문의를 시작하세요.")

def log_conversation(role: str, content: str):
    """대화 내용을 로그 목록에 기록합니다 (CSV 다운로드용)."""
    if st.session_state.is_logging_enabled:
        log_entry = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "session_id": st.session_state.session_id,
            "model": st.session_state.model_name,
            "role": role,
            "content": content
        }
        st.session_state.chat_log.append(log_entry)

def download_log():
    """세션 로그를 CSV 파일로 변환하여 다운로드합니다."""
    if not st.session_state.chat_log:
        st.warning("다운로드할 대화 로그가 없습니다.")
        return

    df = pd.DataFrame(st.session_state.chat_log)
    csv_buffer = io.StringIO()
    df.to_csv(csv_buffer, index=False)
    
    # 다운로드 버튼에 데이터를 연결
    st.session_state.download_data = csv_buffer.getvalue().encode('utf-8')
    st.session_state.download_filename = f"chat_log_{st.session_state.session_id}.csv"

# --- Streamlit UI 설정 ---

st.set_page_config(
    page_title="에버랜드 고객 응대 챗봇 (Gemini API)",
    page_icon="🎡",
    layout="wide"
)

# 세션 초기화
initialize_session()

# --- 사이드바 설정 (API 키, 모델, 제어) ---

with st.sidebar:
    st.title("Gemini 챗봇 설정")

    # 1. API 키 입력 (st.secrets 또는 임시 UI)
    try:
        api_key = st.secrets['GEMINI_API_KEY']
        st.session_state.api_key = api_key
        st.success("API 키가 Streamlit Secrets에서 로드되었습니다.")
    except Exception:
        api_key_input = st.text_input(
            "Gemini API Key (임시 입력)",
            type="password",
            value=st.session_state.api_key or ""
        )
        if api_key_input:
            st.session_state.api_key = api_key_input
        if not st.session_state.api_key:
            st.warning("Gemini API 키를 입력해주세요.")

    # 2. 모델 선택 (gemini-2.5-flash 기본)
    available_models = ["gemini-2.5-flash", "gemini-2.5-pro"]
    st.session_state.model_name = st.selectbox(
        "사용할 Gemini 모델 선택",
        options=available_models,
        index=available_models.index(DEFAULT_MODEL)
    )

    st.markdown("---")
    st.subheader("대화 및 로그 제어")
    
    # 3. 대화 초기화 버튼
    if st.button("🔄 대화 초기화", on_click=clear_chat):
        pass # clear_chat 함수가 이미 호출됨

    # 4. CSV 자동 기록 옵션
    st.session_state.is_logging_enabled = st.checkbox(
        "📝 대화 자동 기록 (CSV용)",
        value=st.session_state.is_logging_enabled
    )

    # 5. 로그 다운로드 버튼
    download_log() # 다운로드 데이터 업데이트
    if 'download_data' in st.session_state and st.session_state.download_data:
        st.download_button(
            label="⬇️ 대화 로그 다운로드 (CSV)",
            data=st.session_state.download_data,
            file_name=st.session_state.download_filename,
            mime="text/csv"
        )
    else:
        st.button("⬇️ 대화 로그 다운로드 (CSV)", disabled=True)
        
    st.markdown("---")
    # 6. 세션 정보 표시
    st.info(f"""
        **세션 정보**
        - **사용 모델:** `{st.session_state.model_name}`
        - **세션 ID:** `{st.session_state.session_id}`
    """)


# --- 메인 앱 로직 ---
st.header("🎡 에버랜드 고객 불만 응대 챗봇")
st.caption("고객님의 소중한 의견을 경청하고 문제를 해결하기 위해 최선을 다하겠습니다.")

# 챗봇 인스턴스 초기화
if st.session_state.api_key:
    try:
        # API 클라이언트 초기화
        client = genai.Client(api_key=st.session_state.api_key)
        
        # Chat 객체 초기화 (Streamlit 세션에 저장)
        if 'chat' not in st.session_state or st.session_state.chat.model_name != st.session_state.model_name:
            
            # system_instruction 인수를 types.GenerateContentConfig를 통해 전달하도록 수정
            config = types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT
            )
            
            st.session_state.chat = client.chats.create(
                model=st.session_state.model_name,
                config=config # config 객체를 키워드 인수로 전달
            )
            
            # 이전 history를 새 chat object로 마이그레이션
            for msg in st.session_state.messages:
                # user role만 chat object에 다시 추가 (assistant 메시지는 API 응답 시 자동으로 추가됨)
                if msg["role"] == "user":
                    try:
                        # chat object는 History 객체로 저장하기 때문에, 텍스트만 전송
                        st.session_state.chat.send_message(msg["content"], stream=False)
                    except Exception as e:
                        print(f"History migration failed for user message: {e}")


        # --- 대화 히스토리 출력 ---
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        # --- 대화 턴 제한 확인 ---
        # 사용자 메시지를 보낸 횟수 (assistant 메시지 제외)
        user_turn_count = len([m for m in st.session_state.messages if m["role"] == "user"])
        
        if user_turn_count >= MAX_TURNS:
            st.error(f"⚠️ **대화 턴 제한 알림:** 대화가 {MAX_TURNS}턴을 초과했습니다. 원활한 고객 응대를 위해 **'대화 초기화'** 버튼을 눌러 새로운 세션으로 다시 시작해주세요.")
            st.stop() # 더 이상의 사용자 입력 및 API 호출을 막음


        # --- 사용자 입력 처리 ---
        if prompt := st.chat_input("불편 사항을 말씀해주세요."):
            
            # 1. 사용자 메시지 기록 및 출력
            st.session_state.messages.append({"role": "user", "content": prompt})
            log_conversation("user", prompt)
            
            with st.chat_message("user"):
                st.markdown(prompt)

            # 2. Gemini API 호출
            with st.chat_message("assistant"):
                
                try:
                    # 스트리밍 응답 활성화
                    response = st.session_state.chat.send_message(prompt, stream=True)
                    
                    full_response = ""
                    message_placeholder = st.empty()
                    for chunk in response:
                        if chunk.text is not None:
                            full_response += chunk.text
                            # 스트리밍 텍스트를 실시간으로 업데이트
                            message_placeholder.markdown(full_response + "▌")
                            
                    message_placeholder.markdown(full_response) # 최종 응답 표시

                    # 3. 챗봇 응답 기록 및 출력
                    st.session_state.messages.append({"role": "assistant", "content": full_response})
                    log_conversation("assistant", full_response)

                except APIError as e:
                    # API 에러 처리 (예: Rate Limit, Invalid Key 등)
                    error_message = f"Gemini API 호출 중 에러가 발생했습니다: {e}"
                    st.error(error_message)
                    log_conversation("system_error", error_message)
                except Exception as e:
                    # 기타 예상치 못한 에러 처리
                    error_message = f"예상치 못한 오류가 발생했습니다: {e}"
                    st.error(error_message)
                    log_conversation("system_error", error_message)

    except Exception as e:
        st.error(f"클라이언트 초기화 오류: {e}. API 키를 확인해주세요.")

else:
    st.warning("사이드바에서 Gemini API 키를 입력하거나 Streamlit Secrets을 설정하여 앱을 실행하세요.")