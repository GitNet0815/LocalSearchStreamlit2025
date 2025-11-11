# pip install streamlit
# streamlit run app.py
import streamlit as st
import webbrowser
import pathlib
from localSearch import HybridIndex, crawl_files, build_chunks   # reuse from above



@st.cache_resource
def get_index():
    # get index from stored location or build new

    
    return idx

# Add button to start indexing
if st.button("Rebuild Index"):
    with st.spinner("Rebuilding index..."):
        idx = get_index()
    st.success("Index rebuilt!")
    
# when starting the app, check for the index to be in place
idx = HybridIndex()
# set index directory
dirIndex = "./index_store"
try:
    # load exisitng index or create new
    pathlib.Path(dirIndex).mkdir(parents=True, exist_ok=True)   
    idx.load_index(dirIndex)
except Exception as e:
    st.error(f"Error creating index directory: {e}")

if idx is None:
    st.warning("Index is not built yet. Please wait...")


st.title("Local Semantic PC Search")
q = st.text_input("Search", "")
# Assume index is built by user request
# idx = get_index()

if q:
    results = idx.search(q, final_k=12)
    for ch, score in results:
        st.markdown(f"**{ch.meta['path']}**  — score {score:.3f}")
        st.write(ch.text[:600] + ("..." if len(ch.text) > 600 else ""))
        if st.button(f"Open {pathlib.Path(ch.meta['path']).name}", key=f"open-{ch.meta['path']}-{ch.meta['chunk_id']}"):
            webbrowser.open(f"file:///{ch.meta['path']}")


# otherwise wait for user input
# and display results