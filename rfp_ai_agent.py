import os
import asyncio
import pygsheets
import pandas as pd
from textwrap import dedent
from fastapi import FastAPI
from pydantic import BaseModel

from agno.tools import tool
from agno.agent import Agent
from agno.models.openai import OpenAIChat
from agno.vectordb.pgvector import PgVector
from agno.tools.reasoning import ReasoningTools
from agno.knowledge import Knowledge

# --- 🔑 API KEYS DIRECTEMENT DANS LE CODE ---
os.environ["OPENAI_API_KEY"] = ""  # ✅ Mets ta clé OpenAI ici
# Si tu veux utiliser Anthropic :
# os.environ["ANTHROPIC_API_KEY"] = "sk-ant-api03-XXXXXXXXXXXXXX"

# --- 🔑 CONFIGURATION DU GOOGLE SHEET ---
SHEET_ID = ""  # ✅ Mets ton vrai ID ici
WORKSHEET_TITLE = ""  # ✅ Mets le vrai nom de ton onglet

# --- 🔑 GOOGLE SERVICE ACCOUNT ---
gc = pygsheets.authorize(service_file="service_account.json")

# --- Base de connaissance avec pgvector ---
vector_db = PgVector(
    table_name="markdown_documents",
    db_url="postgresql+psycopg://ai:ai@localhost:5532/ai",
)
knowledge_base = Knowledge(vector_db=vector_db)

# Vérifie le dossier Markdown
if not os.path.exists("Markdown"):
    os.makedirs("Markdown")

files_in_markdown = [f for f in os.listdir("Markdown") if f.endswith(".md")]
if not files_in_markdown:
    with open("Markdown/test.md", "w", encoding="utf-8") as f:
        f.write("# Company Knowledge Base\n\n")
        f.write("We support Single Sign-On (SSO) via SAML 2.0.\n")
        f.write("We are SOC 2 Type II certified.\n")
        f.write("We offer 24/7 email and chat support.\n")
        f.write("We integrate with Salesforce and Slack.\n")
        f.write("Our uptime SLA is 99.9%.\n")
    print("⚠️ Aucun fichier Markdown trouvé — fichier de test créé : Markdown/test.md")

# --- Fonction async pour charger les fichiers ---
async def load_markdown_files():
    nb_files = 0
    for root, _, files in os.walk("Markdown"):
        for file in files:
            if file.endswith(".md"):
                path = os.path.join(root, file)
                with open(path, "r", encoding="utf-8") as f:
                    content = f.read()
                    await knowledge_base.add_content_async(content, metadata={"source": file})
                    nb_files += 1
    print(f"📚 {nb_files} fichier(s) Markdown indexé(s) dans la base de connaissance.")

# --- Outils Google Sheets ---
@tool(
    name="read_sheet_as_df",
    description="Read an entire Google Sheets worksheet as a pandas DataFrame.",
    show_result=True,
)
def read_sheet_as_df(sheet_id: str, worksheet_title: str) -> str:
    sh = gc.open_by_key(sheet_id)
    wks = sh.worksheet_by_title(worksheet_title)
    df = wks.get_as_df()
    return df.to_json(orient="records")

@tool(
    name="write_df_to_sheet",
    description="Write a DataFrame to a Google Sheets worksheet using the sheet ID.",
    show_result=True,
)
def write_df_to_sheet(
    df_json: str,
    sheet_id: str,
    worksheet_title: str,
    start_cell: list[int] = [1, 1],
) -> str:
    df = pd.read_json(df_json)
    sh = gc.open_by_key(sheet_id)
    try:
        wks = sh.worksheet_by_title(worksheet_title)
    except pygsheets.WorksheetNotFound:
        wks = sh.add_worksheet(worksheet_title)
    wks.clear()
    wks.set_dataframe(df, start=tuple(start_cell))
    return f"✅ Successfully wrote DataFrame to worksheet '{worksheet_title}' in sheet '{sheet_id}'."

# --- Configuration de l'agent ---
rfp_agent = Agent(
    name="RFP Agent",
    model=OpenAIChat(id="gpt-4o"),
    instructions=dedent("""
    You are an RFP (Request-for-Proposal) agent.
    Your role is to assist with completing RFP spreadsheets by using the knowledge base and Google Sheets tools.
    Analyze the sheet, fill missing fields based on the knowledge base, and rewrite the updated data back.
    """),
    knowledge=knowledge_base,
    search_knowledge=True,
    tools=[ReasoningTools(add_instructions=True), read_sheet_as_df, write_df_to_sheet],
)

# --- API FastAPI ---
app = FastAPI()

@app.on_event("startup")
async def startup_event():
    await load_markdown_files()

class PromptRequest(BaseModel):
    prompt: str

@app.post("/v1")
async def run_agent(req: PromptRequest):
    loop = asyncio.get_event_loop()
    response = await loop.run_in_executor(None, lambda: rfp_agent.run(req.prompt))
    return {"response": str(response)}

# --- Exécution directe (mode test) ---
if __name__ == "__main__":
    asyncio.run(load_markdown_files())
    rfp_agent.print_response(f"""
        Answer all the questions in the RFP spreadsheet based on our company knowledge base,
        only the 'Response / Answer' column should be updated.
        Sheet ID: '{SHEET_ID}'
        Worksheet title: '{WORKSHEET_TITLE}'
    """, stream=True)
