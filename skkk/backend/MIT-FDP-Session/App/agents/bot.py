from langchain_groq import ChatGroq
# pyrefly: ignore [missing-import]

from langchain_core.tools import tool  

from langchain_community.tools import DuckDuckGoSearchRun

from dotenv import load_dotenv


from App.service.embedding_service import EmbeddingService

load_dotenv()

# query = "What is Generative AI?"
# response = llm.invoke(query).content
@tool 
def retrieve_data_from_pdf(query):
    """
    This tool is used to retrieve data from the pdf document.   
    """
    embedding_service = EmbeddingService()
    context = embedding_service.retrieve_from_pdf(query)
    return "\n\n".join(context)
    
   
class PDFBot:
    def __init__(self):
        self.retrieve_data_from_pdf = retrieve_data_from_pdf
        self.llm = ChatGroq(
            model="openai/gpt-oss-120b",
            temperature=0.7,
            max_tokens=256
        )
        tools_list = [retrieve_data_from_pdf]
        self.llm_with_tools = self.llm.bind_tools(tools_list)

    def generate_response(self, query):
        return self.llm_with_tools.invoke(query).content


