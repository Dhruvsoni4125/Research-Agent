import os
import json
import streamlit as st
import requests
from typing import List, Dict, Any
from groq import Groq

# Configuration

# if you'd rather keep secrets in a file, load a simple json
# with structure {"SERPER_API_KEY": "...", "GROQ_API_KEY": "..."}
def load_config(path: str = "config.json") -> Dict[str, str]:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as fp:
            return json.load(fp)
    return {}

_config = load_config()

SERPER_API_KEY = _config.get("SERPER_API_KEY") or os.getenv("SERPER_API_KEY")
GROQ_API_KEY = _config.get("GROQ_API_KEY") or os.getenv("GROQ_API_KEY", "")

class GroqSerperAgent:
    def __init__(self, max_iterations: int=3):
        self.max_iterations = max_iterations
        self.search_history  = []
        
        #INITIALIZE GROQ CLIENT
        self.client = Groq(api_key=GROQ_API_KEY)
        #Use the qwen model
        self.model_id= "qwen/qwen3-32b"
    
    def call_serper(self, query: str)-> str:
        url= "https://google.serper.dev/search"
        payload= json.dumps({"q": query, "num": 5})

        # ensure the API key doesn't contain characters that can't be sent in
        # a latin-1 HTTP header (requests/http.client default).  Sometimes
        # copying from docs will introduce non-breaking hyphens or other
        # invisible unicode; strip any non-latin1 codepoints.
        def _clean_header(val: str) -> str:
            return ''.join(ch for ch in str(val) if ord(ch) < 256)

        safe_key = _clean_header(SERPER_API_KEY or "")
        headers= {
            "X-API-KEY": safe_key,
            "Content-Type": "application/json"
        }

        try:
            response= requests.request("POST", url, headers=headers, data=payload)
        except UnicodeEncodeError:
            # give a clearer message than the deep stacktrace
            raise ValueError("SERPER_API_KEY contains characters that cannot be sent in HTTP headers. "
                             "Please remove any fancy punctuation (use '-' not '\u2011').")

        results= response.json()
        snippets= []

        for result in results.get("organic", []):
            snippets.append(f"Title: {result.get('title')}\nSnippet: {result.get('snippet')}\nLink: {result.get('link')}\n")
        return "\n\n".join(snippets)
    
    def _ask_groq( self, system_instruction: str, user_input: str, is_json:bool=False) :
        """Unified wrapper for Groq SDK calls"""
        messages= [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_input}
        ]

        ##Groq user response_format argument for JSON mode

        response_format= {"type": "json_object"} if is_json else None
        chat_completion= self.client.chat.completions.create(
            messages= messages,
            model= self.model_id,
            response_format= response_format,
            temperature= 0.2 ,#lower temperature for lower research


        )   

        return chat_completion.choices[0].message.content

    def critique_and_plan(self, goal: str, content: str) -> Dict[str, Any]:
        system_prompt= """

        You are a Research Evaluator. Check if the context fully answers the user goal.
        You must return a valid JSON object.
        
        JSON structure:
        {
            "is_complete": true/false,
            "missing_data": "what is still unknown",
            "redefined_search_query": "better query for next attempt"
        }
        """
        user_input= f"Goal: {goal}\n\nExisting Knowledge:\n{content}"
        raw_json= self._ask_groq(system_prompt, user_input, is_json=True)

        return json.loads(raw_json)
    
    def run_research(self, topic:str):
        current_query= topic
        st.subheader("🕵️Groq Agent thinking Process")

        for i in range(1, self.max_iterations+1):
            with st.status(f"Iteration {i}: Analyzing with Qwen...", expanded= True) as status:
                st.write(f" Executing Search {current_query}")

                #1.Search
                new_data= self.call_serper(current_query)
                self.search_history.append(new_data)

                #2. Compile and Critique
                full_context= "\n\n".join(self.search_history)
                eval_result= self.critique_and_plan(topic, full_context)

                if eval_result['is_complete']:
                    st.write("✅ Research complete!")
                    status.update(label= "Research complete!", state= "complete", expanded= False)
                    break
                else:
                        st.write("🔍 Research incomplete, refining search query...")
                        current_query= eval_result['redefined_search_query']
                        status.update(label= "Refining search query...", state= "running", expanded= True)
                #3. Final Synthesis
                st.divider()
                with st.spinner("Llama is sythesizing the final report..."):
                    final_system= "You are a Senior Research Analyst. Write a detailed evidence report based on the following research findings. Be concise and focus on answering the original research question."
                    final_report= self._ask_groq(final_system, f"Topic:{topic}\n\n Context:\n{full_context}")

                # return once the loop completes or if research is done
        return final_report
            

#Streamlit UI
st.set_page_config(page_title= "Groq Research Agent", page_icon= "🔍", layout= "wide")
st.title("🔍 Groq Research Agent")
st.markdown("This version uses Groq' LPUs for ultra fast iterative research loops.")

#Environment Check
if not GROQ_API_KEY or not SERPER_API_KEY:
    st.error("Missing AEnvironment Variables! Please set SERPER_API_KEY and GROQ_API_KEY in your environment.")
    st.stop()

research_goal= st.text_area("Target Research Topic: ", placeholder= "e.g. Latest advancements in renewable energy technologies")
max_iters= st.slider("Depth (Iterations)", 1,5,2)

if st.button("Start Research", type= "primary"):
    if research_goal:
        agent= GroqSerperAgent(max_iterations= max_iters)
        report = agent.run_research(research_goal)

        st.markdown("...")
        st.header("Final Report")
        st.markdown(report)

        st.download_button("Download Report.md", report, file_name="groq_research.md")
    else:
        st.warning("Please enter a research topic to start.")                               