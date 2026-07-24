"""
BIST 30 hisse kodlari ve bilinen takma adlari.
Endeks bilesimi ceyreklik gozden geciriliyor, bu liste zaman zaman
Borsa Istanbul'un guncel BIST30 listesiyle karsilastirilip guncellenmeli.
"""

BIST30 = {
    "AKBNK": ["akbank"],
    "ARCLK": ["arcelik", "arçelik"],
    "ASELS": ["aselsan"],
    "ASTOR": ["astor", "astor enerji"],
    "BIMAS": ["bim"],
    "EKGYO": ["emlak konut", "emlakkonut"],
    "ENKAI": ["enka", "enka insaat"],
    "EREGL": ["eregli", "ereğli"],
    "FROTO": ["ford otosan", "fordotosan"],
    "GARAN": ["garanti", "garantibbva"],
    "GUBRF": ["gubre fabrikalari", "gübre fabrikaları"],
    "HEKTS": ["hektas", "hektaş"],
    "ISCTR": ["is bankasi", "iş bankası", "isbank"],
    "KCHOL": ["koc holding", "koç holding"],
    "KOZAL": ["koza altin", "koza altın"],
    "KRDMD": ["kardemir"],
    "MGROS": ["migros"],
    "ODAS": ["odas", "odaş"],
    "PETKM": ["petkim"],
    "PGSUS": ["pegasus"],
    "SAHOL": ["sabanci", "sabancı", "sabanci holding"],
    "SASA": ["sasa", "sasa polyester"],
    "SISE": ["sisecam", "şişecam"],
    "TAVHL": ["tav", "tav havalimanlari"],
    "TCELL": ["turkcell"],
    "THYAO": ["thy", "turk hava yollari", "türk hava yolları"],
    "TOASO": ["tofas", "tofaş"],
    "TUPRS": ["tupras", "tüpraş"],
    "YKBNK": ["yapi kredi", "yapı kredi", "yapikredi"],
    "VAKBN": ["vakifbank", "vakıfbank"],
}


def resolve_ticker(text: str) -> str | None:
    """Kullanicinin serbest metninden BIST30 kodunu ya da takma adini yakalar."""
    text_lower = text.lower()
    for code, aliases in BIST30.items():
        if code.lower() in text_lower:
            return code
        for alias in aliases:
            if alias in text_lower:
                return code
    return None
