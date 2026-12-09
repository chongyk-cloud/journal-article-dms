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
    """Show readable metrics while exporting the unrounded source values."""
    display = df.copy()
    fraction_columns = ('Precision', 'Recall', 'F1', 'Paragraph exact-match accuracy',
                        'P@5', 'P@10', 'Recall@10', 'MRR@10', 'Hit@10')
    config = {}
    for col in fraction_columns:
        if col in display.columns:
            display[col] = display[col] * 100
            config[col] = st.column_config.NumberColumn(col, format='%.2f%%')
    for col in ('Time (s)', 'ms/paragraph'):
        if col in display.columns:
            config[col] = st.column_config.NumberColumn(col, format='%.3f')
    st.dataframe(display, hide_index=True, use_container_width=True, column_config=config)
    st.download_button(label, df.to_csv(index=False).encode('utf-8'),
                       file_name=key+'.csv', mime='text/csv', key=key)


def performance_chart(frame, index, columns):
    # Metrics are all bounded by 0 and 1. Use a common 0–100% scale.
    try:
        import plotly.express as px
    except ImportError:
        st.bar_chart(frame.set_index(index)[columns] * 100)
        return
    data = frame[[index, *columns]].melt(id_vars=index, var_name='Metric', value_name='Score')
    data['Score'] *= 100
    fig = px.bar(data, x=index, y='Score', color='Metric', barmode='group',
                 color_discrete_sequence=['#2563a6', '#21958a', '#d69336'],
                 labels={'Score': 'Score (%)'}, template='plotly_white')
    fig.update_layout(yaxis=dict(range=[0, 100], ticksuffix='%'),
                      xaxis_title=None, legend_title_text=None, height=380,
                      legend=dict(orientation='h', y=1.12),
                      margin=dict(l=15, r=15, t=35, b=20))
    fig.update_traces(hovertemplate='%{x}<br>Score: %{y:.2f}%<extra>%{fullData.name}</extra>')
    st.plotly_chart(fig, use_container_width=True, key='eval_chart_'+index+'_'+columns[0])


def render_evaluation(nlp, matcher, df, raw_df, prepare_search_index):
    st.title('Model Evaluation')
    st.caption('Named entity recognition and ranked academic document retrieval.')
    tab1, tab2 = st.tabs(['NER Performance', 'Search Performance'])
    # Fixed benchmark files and model configuration; no upload or selection widgets.
    second_name = 'en_core_web_md'
    ner_key = 'eval_ner_clean_v341'
    search_key = 'eval_search_clean_v341'

    with tab1:
        st.subheader('Named Entity Recognition')
        try:
            cases = validate_ner(load_cases('ner_test.json'))
            c1, c2, c3 = st.columns(3)
            c1.metric('Test paragraphs', len(cases))
            c2.metric('Reference entities', sum(len(r['entities']) for r in cases))
            c3.metric('NER approaches', 3)
            st.caption('Fixed synthetic academic benchmark. Reference annotations require team verification for final reporting.')
            st.markdown('**Models:** spaCy Small · spaCy Medium · Hybrid Academic NER')
            if st.button('Run NER Evaluation', type='primary', key='eval_run_ner_clean'):
                st.session_state.pop(ner_key, None)
                with st.spinner('Evaluating entity recognition...'):
                    st.session_state[ner_key] = evaluate_ner(cases, nlp, matcher, second_name)
            if ner_key in st.session_state:
                summary, details, errors, failures = st.session_state[ner_key]
                if failures:
                    st.warning('One or more NER approaches could not complete. Only completed approaches are displayed.')
                    with st.expander('Execution details'):
                        for failure in failures:
                            st.write(failure)
                if not summary.empty:
                    names = {'en_core_web_md': 'spaCy Medium'}
                    summary = summary.assign(Model=summary.Model.replace(names))
                    details = details.assign(Model=details.Model.replace(names)) if 'Model' in details else details
                    errors = errors.assign(Model=errors.Model.replace(names)) if 'Model' in errors else errors
                    common = summary[summary.Scope == 'Common labels'].drop(columns='Scope')
                    st.divider()
                    st.subheader('Model performance comparison')
                    st.caption('Common labels: PERSON, ORG, GPE and DATE. Exact character-span and label matching.')
                    st.caption(f'Completed approaches: {len(common)} / 3')
                    if not common.empty:
                        performance_chart(common, 'Model', ['Precision', 'Recall', 'F1'])
                        show_table(common, 'ner_common_results', 'Download NER results (CSV)')
                    st.caption('Paragraph accuracy requires every evaluated entity to match. Processing time excludes model loading and warm-up. CSV scores use fractions from 0 to 1.')
                    with st.expander('Academic entity extension'):
                        st.caption('JOURNAL and RESEARCH_FIELD are custom labels, not native outputs of the baseline models. This is an additional coverage test.')
                        show_table(summary[summary.Scope == 'Academic extension'].drop(columns='Scope'),
                                   'ner_extension_results', 'Download academic entity results')
                    with st.expander('Per-category results and error analysis'):
                        show_table(details, 'ner_label_results', 'Download per-category results')
                        show_table(errors, 'ner_errors', 'Download recognition errors')
        except Exception as exc:
            st.error('NER evaluation could not complete.')
            with st.expander('Execution details'):
                st.write(str(exc))

    with tab2:
        st.subheader('Academic Search Performance')
        try:
            cases = load_cases('search_test.json')
            c1, c2, c3 = st.columns(3)
            c1.metric('Test queries', len(cases))
            c2.metric('Journal records', f'{len(df):,}')
            c3.metric('Retrieval approaches', 4)
            st.caption('Fixed benchmark with relevance defined from journal metadata and target classifications.')
            st.markdown('**Methods:** Exact entity · TF-IDF · MiniLM · Hybrid Intelligent Search')
            if st.button('Run Search Evaluation', type='primary', key='eval_run_search_clean'):
                st.session_state.pop(search_key, None)
                prepare_search_index(include_journals=True)
                bar = st.progress(0.0)
                try:
                    with st.spinner('Evaluating academic search...'):
                        st.session_state[search_key] = evaluate_search(
                            cases, df, raw_df, progress=lambda i, n: bar.progress(i/n, text=f'Query {i}/{n}'))
                finally:
                    bar.empty()
            if search_key in st.session_state:
                summary, detail, ranks, failures, build_times = st.session_state[search_key]
                st.divider()
                st.subheader('Retrieval performance comparison')
                degraded = summary['Method'].str.contains('semantic degraded', regex=False).any()
                complete = summary[summary['Full benchmark']]
                if failures or degraded or not summary['Full benchmark'].all() or len(summary) < 4:
                    st.warning('Some semantic or retrieval tests did not complete as intended. Degraded or incomplete runs are identified in the results.')
                    if failures:
                        with st.expander('Execution details'):
                            for failure in failures:
                                st.write(failure)
                if not complete.empty:
                    performance_chart(complete, 'Method', ['P@5', 'P@10', 'MRR@10'])
                show_table(summary, 'search_summary', 'Download search results (CSV)')
                st.caption('Scores are averaged across queries. Precision uses fixed top-K denominators; recall uses metadata-derived relevant records. Search times exclude shared vector preparation. CSV scores use fractions from 0 to 1.')
                with st.expander('Per-query results and retrieved documents'):
                    show_table(detail, 'search_per_query', 'Download per-query results')
                    show_table(ranks, 'search_rankings', 'Download ranked documents')
                    if build_times:
                        st.dataframe(pd.DataFrame([{'Preparation': k, 'Time (s)': v} for k, v in build_times.items()]), hide_index=True)
        except Exception as exc:
            st.error('Search evaluation could not complete.')
            with st.expander('Execution details'):
                st.write(str(exc))
