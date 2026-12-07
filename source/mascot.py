"""Gradi, the book's original robot mascot, plus small callout icons (all original SVG)."""


def gradi(mood="happy", body="#4EA8DE", accent="#FF6B6B", size=120, extra=""):
    mouths = {
        "happy": '<path d="M44 66 Q60 80 76 66" stroke="#1D3557" stroke-width="4" fill="none" stroke-linecap="round"/>',
        "wow": '<ellipse cx="60" cy="70" rx="7" ry="9" fill="#1D3557"/>',
        "worried": '<path d="M44 74 Q60 62 76 74" stroke="#1D3557" stroke-width="4" fill="none" stroke-linecap="round"/>',
        "smirk": '<path d="M46 70 Q62 76 76 64" stroke="#1D3557" stroke-width="4" fill="none" stroke-linecap="round"/>',
    }
    eyes = {
        "happy": '<circle cx="45" cy="48" r="8" fill="#fff"/><circle cx="75" cy="48" r="8" fill="#fff"/>'
                 '<circle cx="47" cy="49" r="4" fill="#1D3557"/><circle cx="77" cy="49" r="4" fill="#1D3557"/>',
        "wow": '<circle cx="45" cy="47" r="10" fill="#fff"/><circle cx="75" cy="47" r="10" fill="#fff"/>'
               '<circle cx="45" cy="47" r="5" fill="#1D3557"/><circle cx="75" cy="47" r="5" fill="#1D3557"/>',
        "worried": '<circle cx="45" cy="49" r="8" fill="#fff"/><circle cx="75" cy="49" r="8" fill="#fff"/>'
                   '<circle cx="44" cy="51" r="4" fill="#1D3557"/><circle cx="74" cy="51" r="4" fill="#1D3557"/>'
                   '<path d="M35 36 L52 40 M85 36 L68 40" stroke="#1D3557" stroke-width="3" stroke-linecap="round"/>'
                   '<path d="M96 30 q4 8 0 12 q-4 -4 0 -12" fill="#9ad0ff"/>',
        "smirk": '<circle cx="45" cy="48" r="8" fill="#fff"/><path d="M67 48 h16" stroke="#fff" stroke-width="5" stroke-linecap="round"/>'
                 '<circle cx="47" cy="49" r="4" fill="#1D3557"/>',
    }
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 150" width="{size}" height="{size*1.25:.0f}">
  <line x1="60" y1="8" x2="60" y2="24" stroke="#1D3557" stroke-width="4"/>
  <circle cx="60" cy="8" r="7" fill="{accent}" stroke="#1D3557" stroke-width="3"/>
  <rect x="14" y="22" width="92" height="70" rx="26" fill="{body}" stroke="#1D3557" stroke-width="4"/>
  <rect x="26" y="32" width="68" height="50" rx="18" fill="#1D3557" opacity="0.92"/>
  {eyes.get(mood, eyes["happy"])}
  <g transform="translate(0,-4)">{mouths.get(mood, mouths["happy"]).replace('#1D3557', '#9ef0e4')}</g>
  <circle cx="22" cy="62" r="6" fill="{accent}" opacity="0.8"/><circle cx="98" cy="62" r="6" fill="{accent}" opacity="0.8"/>
  <rect x="34" y="94" width="52" height="42" rx="14" fill="{body}" stroke="#1D3557" stroke-width="4"/>
  <rect x="48" y="104" width="24" height="16" rx="4" fill="#FFF8E7" stroke="#1D3557" stroke-width="2.5"/>
  <path d="M52 112 h4 l3 -5 l4 10 l3 -5 h4" stroke="{accent}" stroke-width="2.2" fill="none"/>
  <path d="M34 108 q-16 4 -20 18" stroke="#1D3557" stroke-width="5" fill="none" stroke-linecap="round"/>
  <path d="M86 108 q16 -6 22 -20" stroke="#1D3557" stroke-width="5" fill="none" stroke-linecap="round"/>
  <circle cx="13" cy="128" r="6" fill="{accent}" stroke="#1D3557" stroke-width="2.5"/>
  <circle cx="109" cy="86" r="6" fill="{accent}" stroke="#1D3557" stroke-width="2.5"/>
  <rect x="40" y="136" width="12" height="10" rx="3" fill="#1D3557"/><rect x="68" y="136" width="12" height="10" rx="3" fill="#1D3557"/>
  {extra}
</svg>'''


ICONS = {
    "intuition": ("#FFB703", '<path d="M12 3a6 6 0 0 0-3.5 10.9V16h7v-2.1A6 6 0 0 0 12 3z" fill="#FFB703" stroke="#1D3557" stroke-width="1.5"/><rect x="9" y="17" width="6" height="2.4" rx="1" fill="#1D3557"/><rect x="10" y="20" width="4" height="1.8" rx="0.9" fill="#1D3557"/>'),
    "math": ("#7B61FF", '<rect x="2" y="2" width="20" height="20" rx="6" fill="#7B61FF"/><path d="M16.5 6.5h-9l5 5.5-5 5.5h9" stroke="#fff" stroke-width="2" fill="none" stroke-linejoin="round"/>'),
    "pitfall": ("#FF6B6B", '<path d="M12 2.5 22 20.5H2z" fill="#FF6B6B" stroke="#1D3557" stroke-width="1.4" stroke-linejoin="round"/><rect x="11" y="8.5" width="2" height="6.5" rx="1" fill="#fff"/><circle cx="12" cy="17.6" r="1.2" fill="#fff"/>'),
    "example": ("#2EC4B6", '<rect x="3" y="2.5" width="18" height="19" rx="4" fill="#2EC4B6" stroke="#1D3557" stroke-width="1.4"/><path d="M7 8h10M7 12h10M7 16h6" stroke="#fff" stroke-width="2" stroke-linecap="round"/>'),
    "fun": ("#F72585", '<circle cx="12" cy="12" r="10" fill="#F72585" stroke="#1D3557" stroke-width="1.4"/><circle cx="8.5" cy="9.5" r="1.4" fill="#fff"/><circle cx="15.5" cy="9.5" r="1.4" fill="#fff"/><path d="M6.5 13.5q5.5 6 11 0z" fill="#fff"/>'),
    "check": ("#43AA8B", '<circle cx="12" cy="12" r="10" fill="#43AA8B" stroke="#1D3557" stroke-width="1.4"/><path d="M7 12.5l3.2 3.2L17.5 8.5" stroke="#fff" stroke-width="2.6" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'),
    "code": ("#1D3557", '<rect x="2" y="3" width="20" height="18" rx="4" fill="#1D3557"/><path d="M9 9l-3 3 3 3M15 9l3 3-3 3" stroke="#9ef0e4" stroke-width="2" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'),
    "source": ("#8D99AE", '<path d="M3 5.5Q7.5 3 12 5.5Q16.5 3 21 5.5V20Q16.5 17.5 12 20Q7.5 17.5 3 20z" fill="#8D99AE" stroke="#1D3557" stroke-width="1.4"/><path d="M12 5.5V20" stroke="#fff" stroke-width="1.6"/>'),
    "summary": ("#4EA8DE", '<rect x="3" y="3" width="18" height="18" rx="5" fill="#4EA8DE" stroke="#1D3557" stroke-width="1.4"/><path d="M7 8h2M11 8h6M7 12h2M11 12h6M7 16h2M11 16h6" stroke="#fff" stroke-width="2" stroke-linecap="round"/>'),
    "interview": ("#FFB703", '<path d="M3 4h18v12H10l-5 4v-4H3z" fill="#FFB703" stroke="#1D3557" stroke-width="1.4" stroke-linejoin="round"/><text x="12" y="13.5" font-size="9" text-anchor="middle" font-family="sans-serif" font-weight="bold" fill="#1D3557">?</text>'),
}


def icon_uri(kind):
    import base64
    color, body = ICONS[kind]
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">{body}</svg>'
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()
