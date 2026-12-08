"""Fixed sentences used when capturing the voice-prompt bank (``stack`` mode).

The bank is captured once per voice, before any target text is known, from
``[ref_text + capture sentence | prompt audio | all-mask canvas]``. Any fluent
sentence of ~25-30 words in the target language works; these are the ones used
for the samples page (English: the LibriTTS rows; other languages: FLEURS).
"""
from typing import Optional

ENGLISH = (
    "The quick brown fox jumps over the lazy dog, and after a short pause "
    "everyone in the room agreed that it was a perfectly ordinary day.")

# One neutral everyday scene, translated per language (the "en" entry is the
# English version, used for the FLEURS English rows; English defaults to ENGLISH).
CAPTURE_TEXTS = {
    'en': 'Yesterday evening we walked slowly through the quiet park near the station, talking about ordinary things while the last light of the day faded gently behind the old trees.',
    'nl': 'Gisterenavond wandelden we rustig door het stille park bij het station, terwijl we over gewone dingen praatten en het laatste licht van de dag langzaam achter de oude bomen verdween.',
    'de': 'Gestern Abend gingen wir langsam durch den stillen Park am Bahnhof, sprachen über ganz gewöhnliche Dinge und sahen zu, wie das letzte Licht des Tages hinter den alten Bäumen verschwand.',
    'fr': 'Hier soir, nous avons marché lentement dans le parc tranquille près de la gare, parlant de choses ordinaires tandis que la dernière lumière du jour disparaissait derrière les vieux arbres.',
    'es': 'Anoche caminamos despacio por el parque tranquilo cerca de la estación, hablando de cosas corrientes mientras la última luz del día se apagaba lentamente detrás de los árboles viejos.',
    'it': "Ieri sera abbiamo camminato lentamente nel parco tranquillo vicino alla stazione, parlando di cose del tutto comuni mentre l'ultima luce del giorno svaniva piano dietro gli alberi più vecchi.",
    'pl': 'Wczoraj wieczorem szliśmy powoli przez cichy park niedaleko dworca, rozmawiając o zupełnie zwykłych sprawach, podczas gdy ostatnie światło dnia powoli gasło za starymi drzewami.',
    'ru': 'Вчера вечером мы медленно шли через тихий парк недалеко от вокзала, разговаривая о самых обычных вещах, пока последний свет дня медленно гас за старыми деревьями.',
    'zh': '昨天傍晚我们慢慢地走过车站附近那座安静的公园，一边聊着平常的小事，一边看着一天最后的光线慢慢消失在老树后面。',
    'ja': '昨日の夕方、私たちは駅の近くの静かな公園をゆっくり歩きながら、ごく普通のことを話し、一日の最後の光が古い木々の向こうへ静かに消えていくのを眺めていました。',
    'ar': 'مساء أمس مشينا ببطء في الحديقة الهادئة القريبة من المحطة، نتحدث عن أمور عادية بينما كان آخر ضوء النهار يتلاشى ببطء خلف الأشجار القديمة.',
    'hi': 'कल शाम हम स्टेशन के पास के शांत पार्क में धीरे धीरे टहलते हुए साधारण बातें करते रहे, जबकि दिन की आख़िरी रोशनी पुराने पेड़ों के पीछे धीरे से ढल रही थी।',
}


def capture_text_for(lang: Optional[str]) -> str:
    """Default capture sentence for ``lang`` (falls back to English)."""
    if not lang or lang == "en":
        return ENGLISH
    return CAPTURE_TEXTS.get(lang, ENGLISH)
