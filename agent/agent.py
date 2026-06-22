from langgraph.graph import StateGraph,END,START
from langgraph.graph.message import add_messages
from langchain.chat_models import init_chat_model
from typing import TypedDict,Annotated
from langgraph.prebuilt import ToolNode
from langchain_core.messages import SystemMessage,AnyMessage,BaseMessage
from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.memory import MemorySaver
from tools.tools import agent_tools
import dotenv
import os
from agent.prompts import profiler_prompt,cleaner_prompt,reviewer_prompt
import logging
from pydantic import BaseModel, Field
import sys
import io
import traceback

logging.basicConfig(level = logging.INFO)
logger = logging.getLogger("Agent")

if not dotenv.load_dotenv(dotenv_path= ".env"):
   logger.exception("ENV NOT CORRECTLY CONFIGURED")
   

class AgentState(TypedDict):
    messages : Annotated[BaseMessage, add_messages]
    dataset_description : str
    dataset_path : str
    Python_code  : str
    Code_description : str
    error_traceback : str
    execution_status : bool

class ProfilerOutput(BaseModel):
   dataset_directory : str = Field(description= "The dataset directory found by searching or mentioned")
   dataset_description : str = Field(description="Concise, Bulleted schema summary")

profiler : BaseChatModel = init_chat_model(
    model = os.getenv("model" , ""),
    model_provider = os.getenv("provider" , ""),
    base_url = os.getenv("model_base_url",""),
    api_key = os.getenv("model_api_key",""),
    temperature  = 0
)

profiler = profiler.bind_tools(tools = agent_tools)
profiler = profiler.with_structured_output(ProfilerOutput)

class DataCleanerOutput(BaseModel):
   status : bool = Field("Status of code cleaner")
   python_code : str = Field("The pure, executable Python code without markdown code blocks or ticks.")

data_cleaner : BaseChatModel = init_chat_model(
    model = os.getenv("model" , ""),
    model_provider = os.getenv("provider" , ""),
    base_url = os.getenv("model_base_url",""),
    api_key = os.getenv("model_api_key",""),
    temperature  = 0
)

data_cleaner = data_cleaner.with_structured_output(DataCleanerOutput)

data_analyst = init_chat_model(
    model = os.getenv("model" , ""),
    model_provider = os.getenv("provider" , ""),
    base_url = os.getenv("model_base_url",""),
    api_key = os.getenv("model_api_key",""),
    temperature  = 0
)

code_reviwer = init_chat_model(
    model = os.getenv("model" , ""),
    model_provider = os.getenv("provider" , ""),
    base_url = os.getenv("model_base_url",""),
    api_key = os.getenv("model_api_key",""),
    temperature  = 0
)

reporter = init_chat_model(
    model = os.getenv("model" , ""),
    model_provider = os.getenv("provider" , ""),
    base_url = os.getenv("model_base_url",""),
    api_key = os.getenv("model_api_key",""),
    temperature  = 0
)

graph = StateGraph(AgentState)

def execute_python_code(code : str):
   
    old_stdout = sys.stdout
    captured_out = sys.stdout = io.StringIO()
    

    namespace = {}
    
    try:

        exec(code, namespace)
        
        return {
            "status": True, 
            "output": captured_out.getvalue(),
            "error": None
        }
        
    except Exception:

        return {
            "status": False, 
            "output": captured_out.getvalue(),
            "error": traceback.format_exc()
        }
        
    finally:
        sys.stdout = old_stdout
    

def CodeExecuter(state : AgentState) -> AgentState:
   code = state.get("Python_code" , None)

   if not code:
      return {
         "execution_status" : False,
         "error_traceback" : "No Code to execute"
      }
   
   status = execute_python_code(code)

   
def ProfilerCall(state : AgentState) -> AgentState:
    responce : ProfilerOutput = profiler.invoke([SystemMessage(profiler_prompt)] + state["messages"])
    
    return {
       "messages" : responce.dataset_description,
       "dataset_path" : responce.dataset_directory,
       "dataset_description" : responce.dataset_description
    }





def to_continue(state : AgentState) ->str:
  message = state["messages"]
  last_message = message[-1]
  if not last_message.tool_calls:
    return "profiler job ended"
  else:
    return "continue"
  
def CleanerCall(state : AgentState) -> AgentState:
    responce : DataCleanerOutput = data_cleaner.invoke([SystemMessage(cleaner_prompt)] + state["messages"])
    return {
       "Python_code" : responce.python_code,
       "Code_description" : responce.code_description
    }

def ReviewerCall(state : AgentState) -> AgentState:
    responce = data_cleaner.invoke([SystemMessage(reviewer_prompt)] + state["messages"])
    return AgentState(messages = responce) 



tools_node = ToolNode(tools = agent_tools)


graph.add_node("Profiler" , ProfilerCall)
graph.add_node("tools" , tools_node)
graph.add_edge("tools" , "Profiler")

graph.set_entry_point("Profiler")


graph.add_node("data_cleaner" , CleanerCall)

graph.add_conditional_edges("Profiler" , to_continue , {
   "profiler job ended" : "data_cleaner",
   "continue" : "tools"
})

graph.add_edge("data_cleaner" , END)

checkpointer = MemorySaver()

app = graph.compile(checkpointer = checkpointer)

if __name__ == "__main__":
    x = app.get_graph().draw_mermaid_png()
    
    with open("architecture.png" , "wb") as f:
        f.write(x)
    
