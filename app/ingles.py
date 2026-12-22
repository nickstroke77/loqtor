"""Palabras en inglés dentro de un texto en español, escritas como se dicen («online» → «onlain»).

La voz lee todo como español: «online» sale «on-li-ne». Acá cada palabra en inglés de uso común se reescribe
como suena en el Río de la Plata, solo para la voz (lo que se muestra en pantalla no cambia). Va después del
diccionario de pronunciación (lo que la persona definió ahí manda) y antes de normalizar.py (así «OK» no se
deletrea como sigla).

No están las palabras que también son españolas («real», «sale», «red», «once», «come», «pie», «son»): cambiarlas
arruinaría el texto en español. El plural con «s» se arma solo («emails» → «imeils»).

Se prueba con tests/test_ingles.py.
"""
import re

PALABRAS = {
    # internet y computación
    "online": "onlain", "on-line": "onlain", "offline": "oflain", "off-line": "oflain",
    "email": "imeil", "e-mail": "imeil", "mail": "meil", "gmail": "yimeil", "inbox": "ínbox",
    "web": "ueb", "website": "uébsait", "site": "sait", "wifi": "uaifai", "wi-fi": "uaifai",
    "software": "sóftuer", "hardware": "járduer", "firmware": "férmuer", "malware": "málguer",
    "router": "ráuter", "server": "sérver", "cloud": "claud", "backup": "bákap", "login": "lóguin",
    "logout": "lógaut", "password": "pásuord", "user": "iúser", "username": "iúsernéim", "browser": "bráuser",
    "download": "dáunlod", "upload": "áplod", "update": "ápdeit", "upgrade": "ápgreid", "reset": "risét",
    "click": "clic", "mouse": "maus", "laptop": "láptop", "notebook": "nóutbuk", "desktop": "désktop",
    "smartphone": "esmártfon", "smartwatch": "esmártuoch", "tablet": "táblet", "streaming": "estrímin",
    "stream": "estrím", "podcast": "pódcast", "playlist": "pléilist", "feedback": "fídbak", "cookie": "cúki",
    "cookies": "cúkis", "spam": "espám", "bug": "bag", "debug": "dibág", "deploy": "diplói", "frontend": "fróntend",
    "backend": "bákend", "framework": "fréimuork", "open source": "óupen sors", "machine learning": "mashín lérnin",
    "deep learning": "dip lérnin", "big data": "big déita", "chatbot": "chátbot", "prompt": "prómt",
    "dashboard": "dáshbord", "workflow": "uórkflou", "interface": "ínterfeis", "keyboard": "kíbord",
    "touch": "tach", "screen": "escrín", "screenshot": "escrínshot", "display": "displéi", "gadget": "gáyet",
    "app": "ap", "apps": "aps", "feed": "fid", "post": "poust",
    "blogger": "blóguer", "like": "laik", "likes": "laiks", "follower": "fálouer", "followers": "fálouers",
    "influencer": "inflúenser", "youtuber": "iutúber", "hashtag": "jáshtag", "selfie": "sélfi",
    "spoiler": "espóiler", "trending": "tréndin", "fake news": "féik nius", "fake": "féik",
    "newsletter": "niúsleter", "e-commerce": "icómers", "ecommerce": "icómers", "delivery": "delíveri",
    "smart": "esmárt", "home": "joum", "homepage": "jóumpeich", "hacker": "jáker", "hackers": "jákers",
    "gamer": "guéimer", "game": "gueim", "games": "gueims", "gaming": "guéimin", "player": "pléier",
    "joystick": "yóistik", "streamer": "estrímer", "zoom": "zum", "meet": "mit",
    # empresas y marcas muy comunes
    "google": "gúguel", "youtube": "iutúb", "facebook": "féisbuk", "twitter": "tuíter", "whatsapp": "guasáp",
    "iphone": "áifon", "ipad": "áipad", "apple": "ápel", "microsoft": "máicrosoft", "windows": "uíndous",
    "office": "ófis", "outlook": "áutluk", "spotify": "espótifai", "amazon": "ámazon", "linkedin": "linkedín",
    "tiktok": "tiktók", "airbnb": "erbiánbi", "chatgpt": "chat yi pi tí", "openai": "óupen ei ái",
    "android": "ándroid", "playstation": "pléisteishon", "xbox": "éxbox",
    "macbook": "mákbuk", "icloud": "áiclaud", "airpods": "érpods", "itunes": "áitiuns",
    # trabajo y negocios
    "marketing": "márketin", "manager": "mánayer", "management": "mánayment", "meeting": "mítin",
    "team": "tim", "staff": "estáf", "startup": "estártap", "business": "bísnes", "coaching": "cóuchin",
    "coach": "couch", "freelance": "frílans", "freelancer": "frílanser", "home office": "jóum ófis",
    "deadline": "dédlain", "brainstorming": "bréinstormin", "branding": "brándin", "know-how": "nóujau",
    "networking": "nétuorkin", "partner": "pártner", "ceo": "si i óu", "target": "tárguet", "budget": "báyet",
    "performance": "perfórmans", "benchmark": "bénchmark", "outsourcing": "autsórsin", "know how": "nóujau",
    "call center": "col sénter", "call": "col", "sponsor": "espónsor", "stock": "estok",
    "leasing": "lísin", "trading": "tréidin", "broker": "bróuker", "crowdfunding": "cráudfandin",
    "feedbacks": "fídbaks", "background": "bákgraund", "insight": "ínsait", "insights": "ínsaits",
    "engagement": "engéichment", "customer": "cástomer", "support": "sopórt", "help desk": "jélp desk",
    "low cost": "lou cost", "premium": "prímium", "outlet": "áutlet", "shopping": "shópin",
    # vida diaria, cultura y deportes
    "ok": "okéi", "okay": "okéi", "weekend": "uíkend", "happy hour": "jápi áuer", "show": "shou",
    "reality": "riáliti", "reality show": "riáliti shou", "remake": "riméik", "trailer": "tréiler",
    "thriller": "tríler", "spin-off": "espinóf", "spinoff": "espinóf", "sitcom": "sítcom", "look": "luk",
    "fashion": "fáshion", "outfit": "áutfit", "jeans": "yins", "sweater": "suéter",
    "sneakers": "esníkers", "fitness": "fítnes", "running": "ránin", "crossfit": "crósfit", "spa": "espá",
    "fast food": "fast fud", "brunch": "branch", "cupcake": "cápkeik", "cheesecake": "chískeik",
    "milkshake": "mílkshéik", "take away": "téik euéi", "food truck": "fud trak",
    "after": "áfter", "after office": "áfter ófis", "living": "lívin",
    "baby shower": "béibi sháuer", "babysitter": "béibisíter", "party": "párti", "rock": "rok",
    "heavy metal": "jévi métal", "playback": "pléibak", "single": "síngol", "hit": "jit", "live": "laiv",
    "streetwear": "estrítuer", "make up": "méikap", "makeup": "méikap", "tour": "tur",
    "ranking": "ránkin", "parking": "párkin", "camping": "cámpin", "spinning": "espínin", "jogging": "yóguin",
    "skate": "esquéit", "hockey": "jóquei", "fair play": "fer pléi",
    "penalty": "pénal", "offside": "ófsaid", "sparring": "espárin", "round": "raund",
    "self-service": "self sérvis", "drive-thru": "dráiv tru", "check-in": "chequín", "check-out": "checáut",
    "boarding pass": "bórdin pas", "free shop": "fri shop", "free": "fri", "full": "ful", "stress": "estrés",
    "light": "lait", "cool": "cul", "sexy": "séxi", "nice": "nais", "random": "rándom", "cringe": "crinch",
    "crush": "crash", "mood": "mud", "hater": "jéiter", "haters": "jéiters",
    "sorry": "sóri", "please": "plis", "thanks": "sénks", "bye": "bai", "hello": "jelóu", "hi": "jai",
    "wow": "guau", "baby": "béibi", "boom": "bum", "boomer": "búmer", "millennial": "miléniel",
    "millennials": "miléniels", "teen": "tin", "teenager": "tinéiyer", "smart tv": "esmárt ti vi",
}

# Las frases antes que las palabras sueltas, y las largas antes que las cortas («e-mail» antes que «mail»).
_CLAVES = sorted(PALABRAS, key=len, reverse=True)
_RE = re.compile(r"(?<!\w)(" + "|".join(re.escape(k).replace(r"\ ", r"\s+") for k in _CLAVES) + r")(s?)(?!\w)",
                 re.I)


def _cambio(m: re.Match) -> str:
    original, plural = m.group(1), m.group(2)
    clave = re.sub(r"\s+", " ", original.lower())
    if plural and clave + "s" in PALABRAS:  # «likes», «apps»: tienen la suya
        return _mayus(original, PALABRAS[clave + "s"])
    nuevo = PALABRAS[clave] + ("s" if plural else "")
    return _mayus(original, nuevo)


def _mayus(original: str, nuevo: str) -> str:
    # Con mayúscula inicial (o todo en mayúsculas) queda con mayúscula inicial: en mayúsculas lo deletrearía como sigla.
    return nuevo[:1].upper() + nuevo[1:] if original[:1].isupper() else nuevo


def ingles(texto: str) -> str:
    return _RE.sub(_cambio, texto)
