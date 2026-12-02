from langchain_ollama import ChatOllama
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os

load_dotenv()

os.environ['LANGSMITH_TRACING'] = 'true'
os.environ['LANGSMITH_PROJECT'] = 'Sequential LLM App'

prompt1 = PromptTemplate(
    template='Generate a detailed report on {topic}',
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template='Generate a 5 pointer summary from the following text:\n{text}',
    input_variables=['text']
)

model1 = ChatOllama(
    model='llama3.1',
    temperature=0
)

model2 = ChatOllama(
    model='llama3.1',
    temperature=0
)

parser = StrOutputParser()

chain = prompt1 | model1 | parser | prompt2 | model2 | parser

config = {
    'tags': ['llm app', 'report generation', 'summarization'],
    'metadata': {
        'model': 'llama3.1',
        'model1_temp': 0,
        'parser': 'stroutputparser'
    }
}

result = chain.invoke(
    {'topic': 'Unemployment in Pakistan'},
    config=config
)

print(result)