"""Academic entity extraction: contextual rules for articles, field spans for metadata."""
import ast
import re
import unicodedata
import pandas as pd
from spacy.matcher import PhraseMatcher
from spacy.tokens import Span
from spacy.util import filter_spans

NER_VERSION = 'context-aware-v2'
ENTITY_DESCRIPTIONS = {
    'JOURNAL':'Academic journal or publication', 'RESEARCH_FIELD':'Academic subject or research area',
    'ORG':'Organisation, university or publisher', 'GPE':'Country or city', 'PERSON':'Person or researcher',
    'DATE':'Date or time period', 'LOC':'Geographical location', 'WORK_OF_ART':'Title of a work'
}
ENTITY_COLORS = {'JOURNAL':'#c4b5fd','RESEARCH_FIELD':'#fde68a','ORG':'#86efac','GPE':'#93c5fd',
                 'PERSON':'#f9a8d4','DATE':'#fdba74','LOC':'#67e8f9','WORK_OF_ART':'#d1d5db'}
# Common words should not become subject labels merely because they appear in a taxonomy.
AMBIGUOUS_FIELDS = {'analysis','development','communication','history','music','law','education',
                    'software','energy','medicine','marketing','finance','accounting','aging',
                    'architecture','logic','conservation','radiation','transportation','classics',
                    'instrumentation','surgery','rehabilitation','pollution'}


def clean(value):
    if pd.isna(value): return ''
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', str(value))).strip()


def get_unique_values(df, column):
    return sorted({clean(v) for v in df[column].dropna() if len(clean(v)) >= 2}) if column in df else []


def category_lookup(raw_df):
    lookup = {}
    if raw_df is None or 'Best Categories' not in raw_df: return lookup
    for value in raw_df['Best Categories'].dropna().unique():
        try:
            parsed = ast.literal_eval(str(value))
            if isinstance(parsed, list):
                terms = [clean(v) for v in parsed if clean(v)]
                lookup[', '.join(terms)] = terms
        except (ValueError, SyntaxError):
            pass
    return lookup


def build_entity_dictionary(df, raw_df=None):
    lookup = category_lookup(raw_df)
    fields = set(get_unique_values(df, 'Best Subject Area'))
    for value in get_unique_values(df, 'Best Categories'):
        # Avoid blindly splitting labels that contain internal commas.
        fields.update(lookup.get(value, [value]))
    return {'JOURNAL':get_unique_values(df,'Title'), 'ORG':get_unique_values(df,'Publisher'),
            'GPE':get_unique_values(df,'Country'), 'RESEARCH_FIELD':sorted(fields)}


class AcademicMatcher:
    def __init__(self, nlp, df, raw_df=None):
        self.phrases = PhraseMatcher(nlp.vocab, attr='LOWER')
        self.dictionary = build_entity_dictionary(df, raw_df)
        self.categories = category_lookup(raw_df)
        for label, terms in self.dictionary.items():
            if terms:
                self.phrases.add(label, [nlp.make_doc(t) for t in terms])
        # Exact generated descriptions only, never guess whether article prose is metadata.
        self.metadata = {}
        for row in df[['Document_Text','Title','Publisher','Country','Best Subject Area','Best Categories']].to_dict('records'):
            text = row['Document_Text']
            records = []
            cursor = 0
            for column, label, prefix in [
                ('Title','JOURNAL','The academic journal '),
                ('Publisher','ORG','It is published by '),
                ('Country','GPE','The journal is based in '),
                ('Best Subject Area','RESEARCH_FIELD','Its main research field is '),
                ('Best Categories','RESEARCH_FIELD','It covers the following topics: ')
            ]:
                value = clean(row.get(column,''))
                if not value: continue
                start = text.find(prefix + value, cursor)
                if start < 0: continue
                start += len(prefix)
                terms = self.categories.get(value,[value]) if column == 'Best Categories' else [value]
                pos = start
                for term in terms:
                    s = text.find(term,pos,start+len(value))
                    if s >= 0:
                        records.append((s,s+len(term),label))
                        pos=s+len(term)
                cursor=start+len(value)
            self.metadata[text] = records


def build_matcher(nlp, df, raw_df=None):
    return AcademicMatcher(nlp, df, raw_df)


def journal_context(doc, start, end):
    span = doc[start:end]
    # The matched name needs some title-style capitalisation and a local citation cue.
    if not any(t.text[:1].isupper() for t in span if t.is_alpha): return False
    before = doc[max(0,start-8):start].text.lower().strip()
    after = doc[end:min(len(doc),end+5)].text.lower().strip()
    direct = re.search(r'\b(?:published|appeared|reported)\s+in\s+(?:the\s+)?$|\b(?:the\s+)?journal\s+(?:of\s+)?$|\b(?:in|from)\s+the\s+journal\s*$', before)
    suffix = re.match(r'^\s*(?:journal\b|\(\s*(?:journal|vol\.?|volume)\b)', after)
    return bool(direct or suffix)


def field_context(doc,start):
    before=doc[max(0,start-8):start].text.lower()
    return bool(re.search(r'\b(?:research|studies|study|specialis\w*|specializ\w*|field|discipline|work|degree)\s+(?:in|on|of|into)\s+(?:the\s+)?$', before))


def recognize_entities(nlp, matcher, text, document_kind=None):
    if document_kind != 'Article' and text in matcher.metadata:
        # Structured metadata already supplies authoritative labels. Tokenize it for display.
        doc = nlp.make_doc(text)
        records = matcher.metadata[text]
        spans = [doc.char_span(s,e,label=l,alignment_mode='strict') for s,e,l in records]
        doc.ents = filter_spans([s for s in spans if s is not None])
        # Retain exact character offsets even if a metadata boundary cuts through a token.
        doc.user_data['metadata_records'] = records
        return doc
    doc = nlp(text)
    # Keep statistical named entities; numbers/ordinals are not useful academic entities here.
    baseline = [e for e in doc.ents if e.label_ not in {'CARDINAL','ORDINAL','QUANTITY','PERCENT','MONEY','TIME'}]
    rules=[]
    for mid,start,end in matcher.phrases(doc):
        label=nlp.vocab.strings[mid]
        span=Span(doc,start,end,label=label)
        overlapping=[e for e in baseline if e.start < end and e.end > start]
        proper=any(t.text[:1].isupper() for t in span if t.is_alpha)
        if label=='JOURNAL':
            if not journal_context(doc,start,end): continue
        elif label=='ORG':
            # Do not turn common publisher names into organisations in ordinary prose.
            if not proper: continue
            if len(span)==1 and not any(e.label_=='ORG' for e in overlapping) and not journal_context(doc,start,end): continue
            if any(e.label_ not in {'ORG','WORK_OF_ART'} for e in overlapping): continue
        elif label=='GPE':
            if not proper or any(e.label_ not in {'GPE','LOC'} for e in overlapping): continue
        elif label=='RESEARCH_FIELD':
            if len(span)==1 and span.text.casefold() in AMBIGUOUS_FIELDS and not field_context(doc,start): continue
            if any(e.label_ in {'PERSON','ORG','GPE','LOC','DATE'} for e in overlapping): continue
        rules.append(span)
    # Explicit citation rules can override statistical spans. Other rules are conservative.
    priority={'JOURNAL':4,'ORG':3,'GPE':2,'RESEARCH_FIELD':1}
    rules.sort(key=lambda s:(-(s.end-s.start),-priority.get(s.label_,0),s.start))
    chosen=[]; occupied=set()
    for s in rules:
        positions=set(range(s.start,s.end))
        if not positions & occupied:
            chosen.append(s); occupied.update(positions)
    chosen.extend(e for e in baseline if not set(range(e.start,e.end)) & occupied)
    doc.ents=filter_spans(chosen)
    return doc


def extract_entity_records(doc, document_id=None):
    records=doc.user_data.get('metadata_records')
    if records is None: records=[(e.start_char,e.end_char,e.label_) for e in doc.ents]
    return [{'Document_ID':document_id,'Entity':doc.text[s:e],'Type':label,
             'Description':ENTITY_DESCRIPTIONS.get(label,'Named entity'),'Start':s,'End':e}
            for s,e,label in records]


def get_dictionary_statistics(df, raw_df=None):
    return pd.DataFrame([{'Entity Type':label,'Dictionary Entries':len(terms)}
                         for label,terms in build_entity_dictionary(df,raw_df).items()])
