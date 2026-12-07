
from html import escape

from modules.ner import ENTITY_COLORS


def highlight_document(text, entities):

    # Sort entities by character position
    entities = sorted(
        entities,
        key=lambda entity: entity["Start"]
    )

    parts = []
    position = 0

    for entity in entities:

        start = int(entity["Start"])
        end = int(entity["End"])

        label = entity["Type"]

        # Validate stored positions
        if start < position:
            continue

        if start < 0 or end > len(text) or end <= start:
            continue

        # Text before the entity
        parts.append(
            escape(text[position:start])
        )

        # Entity colour
        color = ENTITY_COLORS.get(
            label,
            "#e5e7eb"
        )

        # Highlight recognised entity
        parts.append(
            f'<mark style="'
            f'background-color:{color};'
            f'color:#111827;'
            f'padding:2px 4px;'
            f'border-radius:4px;">'
            f'{escape(text[start:end])}'
            f'<span style="'
            f'font-size:10px;'
            f'font-weight:bold;'
            f'margin-left:5px;">'
            f'{escape(label)}'
            f'</span></mark>'
        )

        position = end

    # Remaining document text
    parts.append(
        escape(text[position:])
    )

    content = "".join(parts)

    return f"""
        <div style="
            font-family: Arial, sans-serif;
            font-size: 15px;
            line-height: 2;
            color: #1f2937;
            background-color: #ffffff;
            padding: 20px;
            border-radius: 8px;
            white-space: pre-wrap;
            overflow-wrap: anywhere;
        ">{content}</div>
    """
