"""Made-up names and sentences that measure how many names the redaction misses (tests/test_names.py).

``CHECK`` names are not in ``lake/silver/names.py`` and ``CHECK`` sentences were not used to write its rules, so they
show how the redaction does on text it wasn't built for. Never add a CHECK name to the lists to make a test pass.

``{}`` is the full name, ``{first}`` the first name, ``{lower}`` the full name in lower case, ``{upper}`` in capitals and
``{ascii}`` in lower case without special letters, the way people type in a chat.
"""

LANGUAGES = ("en", "az", "tr", "ru")

NAMES = {
    "build": {
        "en": ["Laura Bennett", "James Carter", "Emily Watson", "Mark Ellison", "Olivia Grant", "Peter Lawson",
               "Hannah Moore", "Thomas Reed", "John Smith", "Sarah Collins"],
        "az": ["Aysel Məmmədova", "Elvin Quliyev", "Nigar Həsənova", "Rəşad Əliyev", "Leyla Kərimli", "Tural Aslan",
               "Orxan Şahin", "Səbinə Vəlizadə", "Kamran Ağa", "Günel Rzayeva"],
        "tr": ["Ayşe Yılmaz", "Mehmet Demir", "Elif Kaya", "Mustafa Çelik", "Zeynep Arslan", "Emre Doğan", "Fatma Koç",
               "Burak Aydın", "Selin Öztürk", "Can Polat"],
        "ru": ["Анна Иванова", "Сергей Петров", "Ольга Смирнова", "Дмитрий Козлов", "Елена Попова", "Иван Соколов",
               "Мария Лебедева", "Алексей Новиков", "Наталья Морозова", "Павел Волков"],
    },
    "check": {
        "en": ["Winifred Oakes", "Alistair Penhaligon", "Rosalind Thackeray", "Desmond Achebe", "Ingrid Solberg",
               "Cormac Delaney", "Philippa Marsh", "Lionel Prewitt", "Tabitha Crowe", "Barnaby Finch"],
        "az": ["Zülfüqar Cəbiyev", "Mehparə Dadaşova", "Balakişi Nəcəfli", "Xuraman Tağızadə", "Əbülfət Mirzə",
               "Solmaz Qaraca", "Tərlan Bağır", "Püstəxanım Sadıqova", "Nüsrət Qoca", "Ülkər Dəmirçi"],
        "tr": ["Nurettin Karaca", "Şükufe Nihal", "Bilgehan Tuna", "Perihan Altıntaş", "Cevdet Uzun", "Müzeyyen Toprak",
               "Rıfat Ilgaz", "Hacer Bulut", "Tevfik Soylu", "Nebahat Akın"],
        "ru": ["Прасковья Дёмина", "Зинаида Рыкова", "Арсений Чудинов", "Клавдия Шубина", "Прохор Лужин",
               "Таисия Огнева", "Елисей Громов", "Глафира Зимина", "Тихон Бережной", "Серафима Кротова"],
    },
}  # fmt: skip

SENTENCES = {
    "build": {
        "en": ["Hi, I'm {}. Can I book for tomorrow?", "My name is {}.", "{} here, where is my order?",
               "Please call {} back today.", "The appointment is for {} on Monday.", "my name is {lower}",
               "Thanks, {first}!"],
        "az": ["Salam, mən {}. Sabah vaxt var?", "Adım {}.", "Zəhmət olmasa {} ilə əlaqə saxlayın.",
               "Qəbul {} üçündür.", "{} yazır, sifarişim haradadır?", "salam men {ascii}",
               "Salam {first} xanım, sifarişiniz hazırdır."],
        "tr": ["Merhaba, ben {}. Yarın yer var mı?", "Adım {}.", "Lütfen {} ile iletişime geçin.", "Randevu {} için.",
               "{} yazıyor, siparişim nerede?", "merhaba ben {lower}", "Teşekkürler, {first}."],
        "ru": ["Здравствуйте, я {}. Есть время завтра?", "Меня зовут {}.", "Перезвоните, пожалуйста, {}.",
               "Запись для {} на понедельник.", "{} пишет, где мой заказ?", "меня зовут {lower}", "Спасибо, {first}!"],
    },
    "check": {
        "en": ["Good morning, this is {} speaking.", "The parcel was signed for by {}.", "Name: {}",
               "Dear {first}, your booking is confirmed.", "I am {lower} and i want a refund", "Best regards,\n{}",
               "{upper}", "Could you move {}'s visit to Friday?"],
        "az": ["Axşamınız xeyir, bu {}-dir.", "Bağlamanı {} qəbul edib.", "Ad, soyad: {}",
               "Hörmətli {first}, qəbulunuz təsdiqləndi.", "menim adim {ascii}", "Hörmətlə,\n{}", "{upper}",
               "Həkim {} sabah işləyir?"],
        "tr": ["İyi akşamlar, adım soyadım {}.", "Kargoyu {} teslim aldı.", "Ad Soyad: {}",
               "Sayın {first}, randevunuz onaylandı.", "benim adım {ascii}", "Saygılarımla,\n{}", "{upper}",
               "Doktor {} yarın çalışıyor mu?"],
        "ru": ["Добрый вечер, это {}.", "Посылку забирает {}.", "ФИО: {}", "Уважаемый клиент {first}, запись подтверждена.",
               "мое имя {lower}", "С уважением,\n{}", "{upper}", "Врач {} работает завтра?"],
    },
}  # fmt: skip

# Ordinary messages without a name: how much harmless text is hidden by mistake.
NO_NAME = {
    "en": ["Can I book a table for two tomorrow?", "My order hasn't arrived yet.", "Is the clinic open on Sunday?",
           "I am looking for a red jacket in size M.", "this is not what i ordered", "Do you ship to Germany?",
           "The price on the website is different.", "I'm sorry, we are closed on Monday.", "Will it work with an iPhone?",
           "Please send the invoice again.", "i am very unhappy with the service", "Mark the order as paid, please.",
           "May is fully booked.", "How much does a dental cleaning cost?", "It's still not working"],
    "az": ["Sabah saat üçdə yer var?", "Sifarişim hələ gəlməyib.", "Bazar günü işləyirsiniz?", "Çatdırılma neçəyədir?",
           "Mən qırmızı pencək axtarıram.", "men sifarisi legv etmek isteyirem", "Bakı daxilində çatdırılma pulsuzdur.",
           "Qiymətlər saytda fərqlidir.", "Zəhmət olmasa qaiməni yenidən göndərin.", "Mən razıyam, təsdiq edin.",
           "Kartla ödəniş mümkündür?", "Ünvanınız haradadır?", "Bu xidmət neçə dəqiqə çəkir?", "mən hələ gözləyirəm",
           "Endirim nə vaxt bitir?"],
    "tr": ["Yarın saat üçte yer var mı?", "Siparişim hâlâ gelmedi.", "Pazar günü açık mısınız?", "Kargo ücreti ne kadar?",
           "Ben kırmızı bir ceket arıyorum.", "ben siparişi iptal etmek istiyorum", "İstanbul içi teslimat ücretsiz mi?",
           "Fiyatlar sitede farklı.", "Lütfen faturayı tekrar gönderin.", "Kartla ödeme yapabilir miyim?",
           "Adresiniz nerede?", "Deniz manzaralı oda var mı?", "ben hala bekliyorum", "İndirim ne zaman bitiyor?",
           "Güneş gözlüğü satıyor musunuz?"],
    "ru": ["Есть место завтра в три часа?", "Мой заказ ещё не пришёл.", "Вы работаете в воскресенье?",
           "Сколько стоит доставка?", "Я ищу красную куртку.", "я хочу отменить заказ", "Доставка по Москве бесплатная?",
           "Цены на сайте отличаются.", "Пришлите, пожалуйста, счёт ещё раз.", "Можно оплатить картой?",
           "Где вы находитесь?", "Это не то, что я заказывал.", "я всё ещё жду", "Когда закончится скидка?",
           "Подойдёт ли это для айфона?"],
}  # fmt: skip

# Brands, places and products: capitalised, but not people. Some of these are hidden, which is accepted.
BRANDS_AND_PLACES = {
    "en": ["Do you deliver to New York?", "Is the Samsung Galaxy in stock?", "I found you on Google Maps.",
           "The Grand Hotel is fully booked.", "I paid for the Premium Plan.", "Does it work with Microsoft Teams?"],
    "az": ["Gənclik Mall filialı açıqdır?", "Samsung Galaxy var?", "Kapital Bank kartı keçir?", "Nizami küçəsindəyik.",
           "Birbank ilə ödədim.", "Port Baku mağazası haradadır?"],
    "tr": ["Kadıköy şubesi açık mı?", "Samsung Galaxy stokta var mı?", "Yurtiçi Kargo ile mi geliyor?",
           "Garanti Bankası kartı geçiyor mu?", "Taksim Meydanı yakınında mısınız?", "Trendyol üzerinden aldım."],
    "ru": ["Доставляете в Санкт-Петербург?", "Есть Самсунг Галакси?", "Карта Сбербанка подходит?",
           "Я на Невском проспекте.", "Заказал через Яндекс Маркет.", "Почта России доставляет?"],
}  # fmt: skip

_ASCII = str.maketrans("əığöüşçâ", "eigousca")


def lower(name: str) -> str:
    return name.replace("İ", "i").replace("I", "ı" if any(c in name for c in "ığşƏəöüç") else "i").lower()


def upper(name: str, language: str) -> str:
    return (name.replace("i", "İ") if language in ("az", "tr") else name).upper()


def examples(names: str, sentences: str, language: str):
    """(text, the words of the name in it) for every pair of the two sets ("build" or "check")."""
    for name in NAMES[names][language]:
        for sentence in SENTENCES[sentences][language]:
            forms = {
                "first": name.split()[0],
                "lower": lower(name),
                "upper": upper(name, language),
                "ascii": lower(name).translate(_ASCII),
            }
            used = next((form for key, form in forms.items() if f"{{{key}}}" in sentence), name)
            yield sentence.format(name, **forms), used.split()


def missed(redact, names: str, sentences: str, language: str) -> tuple[int, int, list[str]]:
    """(names left whole or in part, all names, the redacted texts that still hold one)."""
    left, total = [], 0
    for text, words in examples(names, sentences, language):
        total += 1
        result = redact(text)
        if any(word in result for word in words):
            left.append(result)
    return len(left), total, left
