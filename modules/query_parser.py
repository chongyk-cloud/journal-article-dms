"""Conservative natural-language parser for academic search constraints.

Topics remain free text for the V3 semantic engine; explicit metadata filters
are never treated as semantic terms. No external model/API is used here.
"""
import re
import unicodedata


def normalize(text):
    return ' '.join(unicodedata.normalize('NFKC', str(text)).split())


def interpret_query(query, countries, selected_scope=None):
    original = normalize(query)
    topic = original.rstrip('?!')
    filters = {'country': None, 'quartile': None}
    warnings = []
    # Extract one unambiguous quartile; do not silently choose between Q1/Q2.
    quartiles = {m.upper() for m in re.findall(r'\bQ[1-4]\b', topic, re.I)}
    if len(quartiles) > 1:
        raise ValueError('Please specify only one journal quartile per search.')
    if quartiles:
        filters['quartile'] = next(iter(quartiles))
        topic = re.sub(r'\bQ[1-4]\b', ' ', topic, flags=re.I)
    # Country constraint is recognised only with explicit geographic syntax.
    country_map = {normalize(c).casefold(): normalize(c) for c in countries if isinstance(c, str) and c.strip()}
    for alias, target in {'UK':'United Kingdom','USA':'United States','US':'United States','U.S.':'United States','U.S.A.':'United States'}.items():
        if target.casefold() in country_map:
            country_map[alias.casefold()] = country_map[target.casefold()]
    if country_map:
        names = '|'.join(re.escape(x) for x in sorted(country_map, key=len, reverse=True))
        m = re.search(r'\b(?:(?:published|based|located|conducted)\s+in|in|from)\s+(?:the\s+)?('+names+r')\s*$', topic, flags=re.I)
        if m:
            filters['country'] = country_map[m.group(1).casefold()]
            topic = topic[:m.start()]
    topic = normalize(topic)
    # Remove optional command framing, but preserve bare named entities/titles.
    topic = re.sub(r'^(?:please\s+)?(?:find|show(?:\s+me)?|search\s+for|look\s+for)\s+', '', topic, flags=re.I)
    scope = None
    # Recognise plural scope words in a search instruction; not singular words in titles.
    m = re.search(r'\b(journals|articles|research papers)\b', topic, flags=re.I)
    if m:
        scope = 'Journal' if m.group(1).casefold() == 'journals' else 'Article'
        topic = topic[:m.start()] + ' ' + topic[m.end():]
    # Strip search framing only when a document type/filter was recognised or
    # when the phrase starts with a generic research instruction.
    if scope or filters['country'] or filters['quartile']:
        topic = re.sub(r'^\s*(?:about|on|related\s+to|mentioning|containing|for)\s+', '', topic, flags=re.I)
        topic = re.sub(r'\s+(?:about|on|related\s+to|mentioning|containing|for)\s*$', '', topic, flags=re.I)
    topic = re.sub(r'^\s*research\s+(?:about|on|into)\s+', '', topic, flags=re.I)
    topic = normalize(topic).strip(' ,;:')
    if topic.casefold() in {'all','the','a','an','research'}:
        topic = ''
    if filters['quartile']:
        if scope == 'Article' or selected_scope == 'Article':
            raise ValueError('Quartiles describe journals, not uploaded articles. Choose journals or remove the quartile.')
        scope = 'Journal'
    if selected_scope and scope and selected_scope != scope:
        raise ValueError('The document type in your query conflicts with the Search in filter. Please make them consistent.')
    scope = selected_scope or scope
    if filters['country'] and scope != 'Journal':
        warnings.append('For uploaded articles, country means a recognised country mention, not the publication country.')
    return {'original': original, 'topic': topic, 'scope': scope, 'filters': filters, 'warnings': warnings}


def eligible_journal_ids(df, quartile):
    """IDs use exactly the same cleaned dataframe as the journal index."""
    if not quartile:
        return None
    return df.loc[df['Best Quartile'].astype(str).str.strip().str.upper().eq(quartile), 'Document_ID'].astype(str).tolist()
