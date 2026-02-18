import os
import logging
import google.cloud.logging
from callback_logging import log_query_to_model, log_model_response
from dotenv import load_dotenv

from google.adk import Agent
from google.adk.agents import SequentialAgent, LoopAgent, ParallelAgent
from google.adk.tools.tool_context import ToolContext
from google.adk.tools.langchain_tool import LangchainTool
from google.adk.models import Gemini
from google.genai import types
from google.adk.tools import exit_loop

from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper

# --- Setup Logging & Env ---
cloud_logging_client = google.cloud.logging.Client()
cloud_logging_client.setup_logging()
load_dotenv()

model_name = os.getenv("MODEL")
RETRY_OPTIONS = types.HttpRetryOptions(initial_delay=1, attempts=6)

# --- Tools (State Management & File Export) ---
def append_to_state(tool_context: ToolContext, field: str, response: str) -> dict[str, str]:
    """จัดการ Session State แยก Key ชัดเจน (pos_data / neg_data)"""
    existing_state = tool_context.state.get(field, [])
    if isinstance(existing_state, str): existing_state = [existing_state]
    tool_context.state[field] = existing_state + [response]
    logging.info(f"[Added to {field}] {response}")
    return {"status": "success"}

def write_file(tool_context: ToolContext, directory: str, filename: str, content: str) -> dict[str, str]:
    """บันทึกไฟล์รายงานสรุปผล (Verdict)"""
    target_path = os.path.join(directory, filename)
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    with open(target_path, "w", encoding="utf-8") as f:
        f.write(content)
    return {"status": "success"}

# --- Agents Setup ---

# Agent A: The Admirer (ฝ่ายสนับสนุน - เน้นด้านวัฒนธรรมและบทบาทส่วนตัว)
admirer = Agent(
    name="admirer",
    model=Gemini(model=model_name, retry_options=RETRY_OPTIONS),
    description="ฝ่ายสนับสนุน: ค้นหาความงดงามทางศิลปะและการอุปถัมภ์วัฒนธรรม",
    instruction="""
    ค้นหาข้อมูล Wikipedia ของ { PROMPT? } โดยเน้น 'patron of the arts', 'fashion influence' และ 'private life'
    เพื่อแสดงให้เห็นถึงมรดกทางวัฒนธรรมและบทบาทในฐานะแม่และสตรีผู้ทรงอิทธิพลทางแฟชั่น
    บันทึกข้อมูลลงใน 'pos_data' โดยใช้เครื่องมือ 'append_to_state'
    """,
    tools=[LangchainTool(tool=WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())), append_to_state]
)

# Agent B: The Critic (ฝ่ายคัดค้าน - เน้นการเมืองและความฟุ่มเฟือย)
critic = Agent(
    name="critic",
    model=Gemini(model=model_name, retry_options=RETRY_OPTIONS),
    description="ฝ่ายคัดค้าน: ค้นหาความขัดแย้งทางการเมืองและสาเหตุของการปฏิวัติ",
    instruction="""
    ค้นหาข้อมูล Wikipedia ของ { PROMPT? } โดยเน้น 'extravagance', 'French Revolution' และ 'Affair of the Diamond Necklace'
    เพื่อแสดงให้เห็นถึงความล้มเหลวในการปรับตัวสู่ระบอบใหม่และผลกระทบต่อเศรษฐกิจฝรั่งเศส
    บันทึกข้อมูลลงใน 'neg_data' โดยใช้เครื่องมือ 'append_to_state'
    """,
    tools=[LangchainTool(tool=WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())), append_to_state]
)

# Agent C: The Judge (ผู้พิพากษา - ตรวจสอบความสมบูรณ์และคุม Loop)
judge = Agent(
    name="judge",
    model=Gemini(model=model_name, retry_options=RETRY_OPTIONS),
    description="ผู้พิพากษา: ตรวจสอบความสมดุลของข้อมูล",
    instruction="""
    ตรวจสอบข้อมูลใน State:
    - ด้านบวก/วัฒนธรรม (pos_data): { pos_data? }
    - ด้านลบ/การเมือง (neg_data): { neg_data? }
    
    หน้าที่:
    1. หากข้อมูลครอบคลุมทั้งบทบาทส่วนตัวและความขัดแย้งทางการเมืองแล้ว ให้สรุปคดีและเรียกใช้ 'exit_loop' ทันที
    2. หากข้อมูลยังขาดน้ำหนักในบางประเด็น ให้สั่งให้ Researcher ค้นหาเพิ่มด้วย Keyword ใหม่
    3. ห้ามสั่งงานซ้ำซ้อนหากมีข้อมูลเดิมใน State อยู่แล้ว
    """,
    tools=[exit_loop],
    before_model_callback=log_query_to_model,
    after_model_callback=log_model_response
)

# --- Workflow Architecture ---

# Step 2: Investigation (Parallel)
investigation_team = ParallelAgent(
    name="investigation_team",
    sub_agents=[admirer, critic]
)

# Step 3: Trial & Review (Loop)
trial_loop = LoopAgent(
    name="trial_loop",
    sub_agents=[investigation_team, judge],
    max_iterations=3
)

# Step 4: Final Output (The Verdict)
verdict_writer = Agent(
    name="verdict_writer",
    model=Gemini(model=model_name, retry_options=RETRY_OPTIONS),
    description="ผู้บันทึกคำตัดสินสุดท้าย",
    instruction="""
    รวบรวมข้อมูล { pos_data } และ { neg_data } เพื่อสรุปคำตัดสินประวัติศาสตร์ของ { PROMPT? }
    จัดหัวข้อให้ชัดเจน:
    1. มรดกทางวัฒนธรรมและแฟชั่น
    2. สาเหตุแห่งความเกลียดชังและวิกฤตการเมือง
    3. คำพิพากษาที่เป็นกลางจากมุมมองปัจจุบัน
    บันทึกลงไฟล์ 'verdict.txt' ในโฟลเดอร์ 'court_reports' ด้วยเครื่องมือ 'write_file'
    """,
    tools=[write_file]
)

court_system = SequentialAgent(
    name="court_system",
    sub_agents=[trial_loop, verdict_writer]
)

# Step 1: The Inquiry
root_agent = Agent(
    name="court_clerk",
    model=Gemini(model=model_name, retry_options=RETRY_OPTIONS),
    description="เจ้าหน้าที่ศาลรับฟ้อง",
    instruction="""
    ต้อนรับผู้ใช้สู่ 'Historical Court' และถามชื่อผู้ที่ต้องรับการพิจารณาคดี (เช่น Marie Antoinette)
    เมื่อได้รับชื่อ ให้ใช้ 'append_to_state' บันทึกลงฟิลด์ 'PROMPT' และเริ่มระบบ 'court_system'
    """,
    tools=[append_to_state],
    sub_agents=[court_system]
)