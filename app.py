from pathlib import Path
import json
import streamlit as st
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
st.set_page_config(page_title='MaintiDoc AI', page_icon='🌸', layout='wide')
st.markdown('''<style>
.stApp {background:linear-gradient(135deg,#fffafd,#fff0f6 65%,#f8f2ff);color:#53364c;}
[data-testid="stSidebar"] {background:#fce2ee;border-right:1px solid #f4c9df;}
[data-testid="stSidebar"] * {color:#70435e!important;}
[data-testid="stMetric"] {background:#fff;border:1px solid #f4c9df;border-radius:22px;padding:22px;box-shadow:0 6px 20px #d66c9b12;}
[data-testid="stMetricValue"] {color:#c34f89!important;}
[data-testid="stMetricLabel"] {color:#79556b!important;}
h1,h2,h3 {color:#63354f!important;}
.stApp p,.stApp label {color:#70435e;}
.hero {padding:34px;border:1px solid #f3bfd8;border-radius:26px;background:linear-gradient(110deg,#ffd6e9,#f9e6ff);margin-bottom:24px;box-shadow:0 8px 30px #c85b9414;}
.hero p {color:#79556b;}.eyebrow {color:#b34c81;font-size:12px;letter-spacing:3px;font-weight:700;}
[data-testid="stHeader"] {background:transparent;}
.stButton button,.stDownloadButton button {background:#fff0f7;color:#9d386c;border:1px solid #eeb5d1;border-radius:14px;}
.stButton button[kind="primary"] {background:#c94f89;color:white;}
[data-baseweb="input"],[data-baseweb="select"],[data-baseweb="textarea"] {background:#fff!important;color:#53364c!important;border-radius:12px;}
[data-testid="stExpander"] {background:#fff9fc;border-radius:16px;}
</style>''', unsafe_allow_html=True)
def files(folder, suffixes=None):
    return sorted(p for p in (DATA/folder).rglob('*') if p.is_file() and not p.name.startswith('.') and (suffixes is None or p.suffix.lower() in suffixes))
texts=files('text'); chunks=files('chunks'); images=files('images',{'.png','.jpg','.jpeg','.webp','.gif'}); tables=files('tables')
pdfs=sorted(DATA.glob('*.pdf'))
@st.cache_resource
def database():
    import chromadb
    return chromadb.PersistentClient(path=str(DATA/'chroma_db'))
collection=None
try:
    if (DATA/'chroma_db'/'chroma.sqlite3').exists():
        client=database(); names=client.list_collections()
        if names:
            name=st.sidebar.selectbox('Collection vectorielle',[getattr(c,'name',c) for c in names]); collection=client.get_collection(name)
except Exception as e:
    st.sidebar.warning(f'Index non accessible : {e}')
st.sidebar.title('🌸 MaintiDoc')
st.sidebar.caption('INTELLIGENT DOCUMENT LAB')
page=st.sidebar.radio('Navigation',['Overview','Visual Explorer','Text & Chunks','Data Tables','Semantic Search'])
st.sidebar.caption('Prototype • ChromaDB local')
st.markdown('<div class="hero"><div class="eyebrow">MULTIMODAL DOCUMENT INTELLIGENCE</div><h1>Beyond documents.</h1><p>Explore the knowledge hidden inside your technical documentation.</p></div>',unsafe_allow_html=True)
if page=='Overview':
    cols=st.columns(4)
    for col,label,value in zip(cols,['Fichiers texte','Vecteurs indexés','Images','Fichiers tableaux'],[len(texts),collection.count() if collection is not None else '—',len(images),len(tables)]): col.metric(label,value)
    st.subheader('Knowledge pipeline')
    for col,label,ready in zip(st.columns(4),['Extraction','Chunking','Indexation','Recherche'],[bool(texts or images or tables),bool(chunks),collection is not None,collection is not None]):
        col.markdown(f'**{label}**'); col.caption('Données disponibles' if ready else 'À vérifier')
    st.subheader('Documents sources')
    for p in pdfs:
        st.download_button(p.name,p.read_bytes(),file_name=p.name,mime='application/pdf')
    st.info('Ce tableau de bord présente les résultats existants. Il ne lance pas de nouvelle extraction.')
elif page=='Visual Explorer':
    st.subheader('Visual Explorer')
    if not images: st.info('Aucune image trouvée.')
    for i,p in enumerate(images):
        if i%2==0: cols=st.columns(2)
        with cols[i%2]: st.image(str(p),caption=p.name,use_container_width=True)
elif page in ['Text & Chunks','Data Tables']:
    items=tables if page=='Data Tables' else texts+chunks
    if not items: st.info('Aucun fichier trouvé.')
    else:
        p=st.selectbox('Explorer un fichier',items,format_func=lambda p:str(p.relative_to(DATA)))
        try:
            if p.suffix.lower()=='.csv': st.dataframe(pd.read_csv(p),use_container_width=True)
            elif p.suffix.lower()=='.json': st.json(json.loads(p.read_text(encoding='utf-8')))
            else: st.text_area('Contenu',p.read_text(encoding='utf-8',errors='replace'),height=500)
        except Exception as e: st.warning(str(e))
        st.download_button('Exporter',p.read_bytes(),file_name=p.name)
else:
    st.subheader('Semantic Search')
    st.caption('Recherche dans les passages indexés — sans génération LLM.')
    model=st.text_input('Modèle Sentence Transformers (exactement celui utilisé pour indexer)')
    query=st.text_input('Votre question',placeholder='What is the Transformer architecture?')
    if st.button('Rechercher',type='primary'):
        if collection is None or not model.strip() or not query.strip(): st.warning('Une collection, le modèle original et une question sont nécessaires.')
        elif collection.count()==0: st.warning('Collection vide.')
        else:
            try:
                from sentence_transformers import SentenceTransformer
                @st.cache_resource
                def encoder(name): return SentenceTransformer(name)
                with st.spinner('Recherche des passages pertinents...'):
                    vector=encoder(model.strip()).encode([query]).tolist()
                    result=collection.query(query_embeddings=vector,n_results=min(5,collection.count()))
                for i,doc in enumerate(result['documents'][0]):
                    meta=(result.get('metadatas') or [[None]*5])[0][i] or {}
                    with st.expander(f'Passage {i+1} • distance {result["distances"][0][i]:.4f}',expanded=i==0):
                        st.write(doc); st.json(meta)
            except Exception as e: st.error(f'Recherche impossible : {e}')
