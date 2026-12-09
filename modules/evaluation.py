"""Reproducible NER and journal-retrieval evaluation; no fabricated scores."""
import json
import time
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
import streamlit as st
from modules.ner import recognize_entities, extract_entity_records, category_lookup, clean
from modules.similarity import (build_search_plan, get_candidate_entities, encode_entities,
                                encode_query, norm)
from modules.search import search_documents, search_ranked_documents
from modules.database import get_connection

DATA = Path(__file__).resolve().parent.parent / 'data'
COMMON = {'PERSON', 'ORG', 'GPE', 'DATE'}
ACADEMIC = COMMON | {'JOURNAL', 'RESEARCH_FIELD'}


def load_cases(filename, upload=None):
    return json.loads(upload.getvalue().decode('utf-8-sig') if upload else (DATA / filename).read_text(encoding='utf-8'))


def validate_ner(cases):
    if not isinstance(cases, list) or not cases:
        raise ValueError('NER test data must be a nonempty JSON list.')
    ids = set()
    for row in cases:
        did, text, entities = row['id'], row['text'], row['entities']
        if not isinstance(did, str) or did in ids or not isinstance(text, str) or not text.strip() or not isinstance(entities, list):
            raise ValueError('Each case needs a unique id, text and entity list.')
        ids.add(did); spans = []
        for e in entities:
            s, t, label = e['start'], e['end'], e['label']
            if not isinstance(s, int) or not isinstance(t, int) or not (0 <= s < t <= len(text)) or label not in ACADEMIC or text[s:t] != e['text']:
                raise ValueError(f'Invalid annotation in {did}: {e}')
            spans.append((s,t))
        spans.sort()
        if any(a[1] > b[0] for a,b in zip(spans,spans[1:])):
            raise ValueError(f'Overlapping annotations in {did}.')
    return cases


def metrics(tp, fp, fn):
    p = tp/(tp+fp) if tp+fp else 0.0
    r = tp/(tp+fn) if tp+fn else 0.0
    return {'TP':tp,'FP':fp,'FN':fn,'Precision':p,'Recall':r,'F1':2*p*r/(p+r) if p+r else 0.0}


def score_ner(cases, predictions, labels):
    """Strict match: document id, character start/end and type must agree."""
    counts=Counter(); by_label=defaultdict(Counter); errors=[]; perfect=0
    for row, predicted in zip(cases,predictions,strict=True):
        gold={(e['start'],e['end'],e['label']) for e in row['entities'] if e['label'] in labels}
        pred={tuple(e) for e in predicted if e[2] in labels}
        perfect+=int(gold==pred)
        for name, spans in [('TP',gold&pred),('FP',pred-gold),('FN',gold-pred)]:
            counts[name]+=len(spans)
            for s,e,label in sorted(spans):
                by_label[label][name]+=1
                if name!='TP': errors.append({'Case':row['id'],'Error':name,'Entity':row['text'][s:e], 'Type':label,'Start':s,'End':e,'Context':row['text']})
    summary=metrics(counts['TP'],counts['FP'],counts['FN'])
    summary['Paragraph exact-match accuracy']=perfect/len(cases)
    details=[{'Label':l,**metrics(by_label[l]['TP'],by_label[l]['FP'],by_label[l]['FN'])} for l in sorted(labels)]
    return summary,details,errors


@st.cache_resource(show_spinner=False)
def load_second_model(name):
    import spacy
    return spacy.load(name)


def evaluate_ner(cases, nlp, matcher, second_name):
    validate_ner(cases)
    runners=[('spaCy Small',lambda text:[(e.start_char,e.end_char,e.label_) for e in nlp(text).ents]),
             ('Hybrid Academic NER',lambda text:[(e['Start'],e['End'],e['Type']) for e in extract_entity_records(recognize_entities(nlp,matcher,text,document_kind='Article'))])]
    failures=[]
    try:
        second=load_second_model(second_name)
        runners.insert(1,(second_name,lambda text:[(e.start_char,e.end_char,e.label_) for e in second(text).ents]))
    except Exception as exc:
        failures.append(f'{second_name}: {exc}')
    summaries=[]; per_label=[]; error_rows=[]
    for name,run in runners:
        try:
            run('Warm-up sentence.'); start=time.perf_counter()
            predictions=[run(row['text']) for row in cases]
            elapsed=time.perf_counter()-start
            for scope,labels in [('Common labels',COMMON),('Academic extension',ACADEMIC-COMMON)]:
                # Extension comparison illustrates native label coverage; not a fair standard-label competition.
                summary,detail,errors=score_ner(cases,predictions,labels)
                summaries.append({'Model':name,'Scope':scope,**summary,'Time (s)':elapsed,'ms/paragraph':elapsed*1000/len(cases)})
                per_label.extend({'Model':name,'Scope':scope,**r} for r in detail)
                error_rows.extend({'Model':name,'Scope':scope,**r} for r in errors)
        except Exception as exc:
            failures.append(f'{name}: {exc}')
    return pd.DataFrame(summaries),pd.DataFrame(per_label),pd.DataFrame(error_rows),failures


def ranking_metrics(ranked, relevant):
    ranked=list(dict.fromkeys(ranked))[:10]; relevant=set(relevant)
    if not relevant: raise ValueError('A retrieval test needs at least one relevant document.')
    return {'P@5':sum(d in relevant for d in ranked[:5])/5,
            'P@10':sum(d in relevant for d in ranked)/10,
            'Recall@10':sum(d in relevant for d in ranked)/len(relevant),
            'MRR@10':next((1/i for i,d in enumerate(ranked,1) if d in relevant),0.0),
            'Hit@10':float(any(d in relevant for d in ranked))}


def corpus_fields(df, raw_df):
    lookup=category_lookup(raw_df); by_id={}
    for row in df.to_dict('records'):
        cats=clean(row['Best Categories']); field=clean(row['Best Subject Area'])
        by_id[str(row['Document_ID'])]={'RESEARCH_FIELD':set(x for x in [field,*lookup.get(cats,[cats])] if x),
            'GPE':{clean(row['Country'])},'ORG':{clean(row['Publisher'])},'JOURNAL':{clean(row['Title'])}}
    return by_id


def relevant_ids(case, fields):
    if 'relevant_ids' in case:
        gold=set(case['relevant_ids']); unknown=gold-set(fields)
        if unknown: raise ValueError(f"Unknown relevant IDs for {case['query']}: {list(unknown)[:3]}")
        return gold
    targets={norm(x) for x in case['targets']}; kind=case['type']
    return {did for did, meta in fields.items() if targets & {norm(x) for x in meta[kind]}}


def evaluate_search(cases,df,raw_df,include_semantic=True,progress=None):
    """Same indexed journal universe, query and explicit category for all methods.
    Default qrels are metadata proxies; custom explicit IDs can be assessor-judged.
    TF-IDF fits the corpus once. MiniLM compares entity labels, not full documents.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    fields=corpus_fields(df,raw_df)
    with get_connection() as conn:
        indexed={str(r[0]) for r in conn.execute("SELECT document_id FROM documents WHERE document_type='Journal'")}
    if indexed!=set(fields):
        raise ValueError('Indexed journals do not exactly match the current CSV. Prepare the full journal index before evaluating.')
    if not isinstance(cases,list) or not cases: raise ValueError('Search cases must be a nonempty JSON list.')
    ids=sorted(fields); titles=df.set_index('Document_ID')['Title'].to_dict()
    qrels=[]
    for case in cases:
        if case['type'] not in ('RESEARCH_FIELD','GPE','ORG','JOURNAL') or not str(case['query']).strip(): raise ValueError('Invalid search case.')
        gold=relevant_ids(case,fields)
        if not gold: raise ValueError(f"No ground-truth records for {case['query']}; review targets.")
        qrels.append(gold)
    tfidf={}; candidates={}; embeddings={}; failures=[]; output=[]; rankings=[]; build_times={}
    for kind in sorted({c['type'] for c in cases}):
        start=time.perf_counter()
        vectorizer=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True)
        matrix=vectorizer.fit_transform([' '.join(sorted(fields[did][kind])) for did in ids])
        tfidf[kind]=(vectorizer,matrix); build_times['TF-IDF '+kind]=time.perf_counter()-start
        if include_semantic:
            try:
                start=time.perf_counter(); pool=get_candidate_entities(kind,'Journal')
                if not pool: raise ValueError('No indexed entities in this category.')
                candidates[kind]=pool; embeddings[kind]=encode_entities(tuple(n for n,_ in pool))
                build_times['MiniLM '+kind]=time.perf_counter()-start
            except Exception as exc:
                failures.append(f'MiniLM {kind}: {exc}'); embeddings.pop(kind,None)
    def collect(case,gold,method,ranked,elapsed):
        output.append({'Query':case['query'],'Category':case.get('group','Other'),'Method':method,'Relevant documents':len(gold),**ranking_metrics(ranked,gold),'Time (s)':elapsed})
        rankings.extend({'Query':case['query'],'Method':method,'Rank':i,'Document_ID':did,'Title':titles.get(did,''),'Relevant':did in gold} for i,did in enumerate(ranked[:10],1))
    for i,(case,gold) in enumerate(zip(cases,qrels)):
        q=case['query']; kind=case['type']
        start=time.perf_counter(); result=search_documents(q,kind,'Journal',limit=10)
        collect(case,gold,'Exact entity',result['Document_ID'].tolist() if not result.empty else [],time.perf_counter()-start)
        start=time.perf_counter(); v,m=tfidf[kind]; scores=(m@v.transform([q]).T).toarray().ravel()
        order=sorted(np.flatnonzero(scores>0),key=lambda j:(-scores[j],str(titles.get(ids[j],'')).casefold(),ids[j]))[:10]
        collect(case,gold,'TF-IDF',[ids[j] for j in order],time.perf_counter()-start)
        if include_semantic and kind in embeddings:
            try:
                start=time.perf_counter(); scores=embeddings[kind]@encode_query(q); pool=candidates[kind]
                selected=np.argsort(-scores,kind='stable')[:8]
                matches=[{'Entity':pool[j][0],'Type':pool[j][1],'Score':float(scores[j]),'Exact':False,'Method':'MiniLM cosine'} for j in selected if scores[j]>=.45]
                result=search_ranked_documents(matches,'Journal',limit=10)
                collect(case,gold,'MiniLM entity search',result['Document_ID'].tolist() if not result.empty else [],time.perf_counter()-start)
            except Exception as exc: failures.append(f'MiniLM {q}: {exc}')
        try:
            start=time.perf_counter(); plan=build_search_plan(q,kind,'Journal',top_k=8)
            result=search_ranked_documents(plan['matches'],'Journal',limit=10)
            method='Hybrid (semantic unavailable)' if plan['semantic_error'] or not include_semantic else 'Hybrid Intelligent Search'
            collect(case,gold,method,result['Document_ID'].tolist() if not result.empty else [],time.perf_counter()-start)
        except Exception as exc: failures.append(f'Hybrid {q}: {exc}')
        if progress: progress(i+1,len(cases))
    # If any hybrid query degraded, label the entire run consistently rather than
    # comparing an incomplete subset of successful queries as the full hybrid.
    if any(r['Method']=='Hybrid (semantic unavailable)' for r in output):
        for r in output+rankings:
            if r['Method'].startswith('Hybrid'):
                r['Method']='Hybrid (semantic degraded)'
    per_query=pd.DataFrame(output); all_metrics=['P@5','P@10','Recall@10','MRR@10','Hit@10','Time (s)']
    summary=per_query.groupby('Method',sort=False)[all_metrics].mean().reset_index()
    summary['Queries completed']=summary['Method'].map(per_query.groupby('Method').size())
    summary['Full benchmark']=summary['Queries completed']==len(cases)
    return summary,per_query,pd.DataFrame(rankings),failures,build_times


def show_table(df, key, label):
    st.dataframe(df,hide_index=True,use_container_width=True)
    st.download_button(label,df.to_csv(index=False).encode('utf-8'),file_name=key+'.csv',mime='text/csv',key=key)


def render_evaluation(nlp,matcher,df,raw_df,prepare_search_index):
    st.title('Model Evaluation')
    st.caption('Compare NLP systems against fixed reference answers. Results are measured, not prefilled.')
    tab1,tab2=st.tabs(['NER evaluation','Search evaluation'])
    with tab1:
        st.subheader('Strict entity recognition benchmark')
        st.info('The bundled examples are synthetic draft annotations. Review and correct them with your teammate before reporting them as verified ground truth. Keep evaluation cases separate from rule tuning.')
        upload=st.file_uploader('Optional reviewed NER JSON',type=['json'],key='eval_ner_gold')
        second=st.selectbox('Second independently trained NER pipeline',['en_core_web_md','en_core_web_trf'],key='eval_second')
        st.caption('Medium is the CPU-friendly default. Transformer requires its separate model package and additional resources.')
        try:
            cases=validate_ner(load_cases('ner_test.json',upload))
            st.write(f'{len(cases)} paragraphs · {sum(len(r["entities"]) for r in cases)} labelled entity occurrences')
            with st.expander('Review annotations'):
                st.dataframe(pd.DataFrame([{'Case':r['id'],'Text':r['text'],'Gold entities':'; '.join(e['text']+' ('+e['label']+')' for e in r['entities'])} for r in cases]),hide_index=True)
                st.download_button('Download test JSON',json.dumps(cases,ensure_ascii=False,indent=2),file_name='ner_test.json',mime='application/json',key='eval_ner_json')
            reviewed=st.checkbox('Both team members have reviewed the selected annotations',key='eval_review_ner')
            if st.button('Run NER model comparison',type='primary',key='eval_run_ner'):
                st.session_state.pop('eval_ner_result',None)
                with st.spinner('Evaluating the same paragraphs with each NER pipeline...'):
                    st.session_state['eval_ner_result']=(evaluate_ner(cases,nlp,matcher,second),reviewed,second,len(cases))
            if 'eval_ner_result' in st.session_state:
                (summary,details,errors,failures),verified,model,n=st.session_state['eval_ner_result']
                st.caption(f'Last run: {n} paragraphs; {model}; annotations '+('review confirmed by user' if verified else 'not review-confirmed'))
                for f in failures: st.warning(f)
                if not summary.empty:
                    common=summary[summary.Scope=='Common labels'].drop(columns='Scope')
                    st.markdown('**Main comparison — PERSON, ORG, GPE, DATE**')
                    show_table(common,'ner_common_results','Download common-label results')
                    st.bar_chart(common.set_index('Model')[['Precision','Recall','F1']])
                    st.caption('Values are fractions from 0 to 1. Paragraph exact-match accuracy requires every evaluated span and type to be correct. Times exclude model loading and one warm-up.')
                    st.markdown('**Additional academic labels — JOURNAL and RESEARCH_FIELD**')
                    st.caption('These custom labels are not native to the pretrained baselines; this is a coverage/extension test, separate from the fair common-label comparison.')
                    show_table(summary[summary.Scope=='Academic extension'].drop(columns='Scope'),'ner_extension_results','Download extension results')
                    with st.expander('Per-label scores and error analysis'):
                        show_table(details,'ner_label_results','Download per-label results')
                        show_table(errors,'ner_errors','Download false positives and false negatives')
        except Exception as exc: st.error(f'NER evaluation could not run: {exc}')
    with tab2:
        st.subheader('Ranked journal retrieval benchmark')
        st.caption('Exact indexed entity search, TF-IDF, MiniLM entity search and the actual hybrid search use the same journal collection and query categories.')
        st.warning('Default relevance labels are based on human-authored target categories and journal metadata, not independent full-text relevance judgments. Use a reviewed JSON with relevant_ids for stronger evaluation.')
        upload=st.file_uploader('Optional reviewed search JSON',type=['json'],key='eval_search_gold')
        try:
            cases=load_cases('search_test.json',upload)
            with st.expander('Review test queries'):
                st.dataframe(pd.DataFrame(cases),hide_index=True)
                st.download_button('Download search test JSON',json.dumps(cases,indent=2),file_name='search_test.json',mime='application/json',key='eval_search_json')
            st.caption('The full journal index is prepared before testing. MiniLM may need to download its weights on the first run.')
            if st.button('Run search evaluation',type='primary',key='eval_run_search'):
                st.session_state.pop('eval_search_result',None)
                prepare_search_index(include_journals=True)
                bar=st.progress(0.0)
                try:
                    with st.spinner('Evaluating all retrieval methods...'):
                        st.session_state['eval_search_result']=(evaluate_search(cases,df,raw_df,progress=lambda i,n:bar.progress(i/n,text=f'Query {i}/{n}')),len(cases),all('relevant_ids' in c for c in cases))
                finally: bar.empty()
            if 'eval_search_result' in st.session_state:
                (summary,detail,ranks,failures,build_times),n,explicit=st.session_state['eval_search_result']
                st.caption(f'Last run: {n} queries; '+('explicit relevance IDs' if explicit else 'metadata-derived or mixed relevance labels'))
                for f in failures: st.warning(f)
                if summary['Method'].str.contains('semantic degraded',regex=False).any():
                    st.warning('At least one hybrid query could not use embeddings. Treat this as a degraded run, not the full semantic system.')
                show_table(summary,'search_summary','Download search summary')
                complete=summary[summary['Full benchmark']]
                if not complete.empty: st.bar_chart(complete.set_index('Method')[['P@5','P@10','MRR@10']])
                if not summary['Full benchmark'].all(): st.warning('Incomplete methods are not directly comparable; inspect errors before reporting.')
                st.caption('Precision denominators remain 5 and 10 even when fewer results are returned. Recall uses all known relevant journal records. Search times exclude shared vector preparation; model/cache effects may affect comparisons.')
                with st.expander('Query details, rankings and preparation time'):
                    show_table(detail,'search_per_query','Download per-query scores')
                    show_table(ranks,'search_rankings','Download ranked documents')
                    st.write(build_times)
        except Exception as exc: st.error(f'Search evaluation could not run: {exc}')
