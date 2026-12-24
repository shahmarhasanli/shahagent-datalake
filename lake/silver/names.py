"""Finds person names by rule, next to the name model in ``redact.py``.

The small model misses names in short sentences, in lower case and in capitals. These rules use what surrounds a
name ("my name is ...", "Hörmətli ...", a sign-off) and lists of common first names in EN, AZ, TR and RU.

When in doubt they hide a word: a lost word costs little, a leaked name can't be taken back.
Any change here redacts differently: raise ``REDACTION_VERSION``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# One character for one character, so positions in the folded text are positions in the original.
_FOLD = str.maketrans("əğıöüşçâîûё’", "egiousc" + "aiuе'")


def fold(text: str) -> str:
    """Lower case without special letters: "Məmmədova", "MƏMMƏDOVA" and "memmedova" become the same."""
    return "".join("i" if char in "İI" else char.lower()[:1] for char in text).translate(_FOLD)


def _words(text: str) -> frozenset[str]:
    return frozenset(fold(text).split())


FIRST_NAMES = _words(
    # en
    """James John Robert Michael William David Richard Joseph Thomas Charles Christopher Daniel Matthew Anthony Mark
    Donald Steven Paul Andrew Joshua Kenneth Kevin Brian George Edward Ronald Timothy Jason Jeffrey Ryan Jacob Gary
    Nicholas Eric Jonathan Stephen Larry Justin Scott Brandon Benjamin Samuel Gregory Frank Alexander Raymond Patrick
    Jack Dennis Jerry Tyler Aaron Jose Adam Nathan Henry Douglas Zachary Peter Kyle Ethan Walter Noah Jeremy Christian
    Keith Roger Terry Sean Austin Gerald Carl Harold Dylan Arthur Lawrence Jordan Jesse Bryan Billy Bruce Gabriel Joe
    Logan Alan Juan Albert Willie Elijah Wayne Randy Vincent Mason Roy Ralph Bobby Russell Bradley Philip Eugene Oliver
    Harry Oscar Leo Max Luke Lucas Simon Martin Stuart Graham Ian Neil Craig Tom Tim Ben Sam Dan Mike Dave Steve Chris
    Nick Matt Rob Bob Bill Jim Alex Tony Greg Jeff Andy Mary Patricia Jennifer Linda Elizabeth Barbara Susan Jessica
    Sarah Karen Lisa Nancy Betty Sandra Margaret Ashley Kimberly Emily Donna Michelle Carol Amanda Melissa Deborah
    Stephanie Rebecca Sharon Laura Cynthia Dorothy Amy Kathleen Angela Shirley Emma Brenda Pamela Nicole Anna Samantha
    Katherine Christine Debra Rachel Carolyn Janet Maria Olivia Heather Helen Catherine Diane Julie Victoria Joyce
    Lauren Kelly Christina Ruth Joan Virginia Judith Evelyn Hannah Andrea Megan Cheryl Jacqueline Madison Teresa Abigail
    Sophia Martha Sara Gloria Janice Kathryn Ann Isabella Judy Charlotte Julia Alice Amber Grace Sophie Lucy Chloe
    Jane Kate Claire Fiona Zoe Ella Mia Ava Lily Molly Holly Rosie Louise Diana Natalie Kathy Jenny Katie Becky Peggy
    """
    # az
    """Aysel Ayxan Aygün Aynur Ayan Aytən Aytac Aydan Ayşən Afaq Afət Arzu Aida Əli Əhməd Əziz Əkbər Əsgər Ənvər Əfqan
    Əminə Əsmər Elvin Elçin Elnur Elşən Elmir Elmira Eldar Eldəniz Elman Elxan Elmar Emin Emil Eltac Elnarə Elnaz Esmira
    Fərid Fərhad Fuad Fikrət Faiq Fəridə Fidan Firuzə Fatimə Günel Günay Gülnar Gülnarə Gülşən Gülay Gülər Gülnaz Gültəkin
    Hüseyn Həsən Həmid Heydər Həcər Hikmət Xəyal Xalid Xanım Xatirə Xədicə Xumar İlqar İlham İlkin İlahə İradə İsmayıl
    İbrahim İsa İlyas İdris Kamran Kənan Kamal Kamil Kəmalə Könül Kübra Leyla Lalə Lamiyə Lətifə Mədinə Məmməd Məhəmməd
    Mahir Murad Mübariz Mirzə Mehman Mətanət Məryəm Mehriban Nigar Nərgiz Nərmin Nərminə Natiq Namiq Nicat Nazim Nadir
    Nəzrin Nuranə Nurlan Nurlana Nuray Novruz Orxan Oqtay Pərvin Pərvanə Qabil Qurban Rəşad Rəşid Rüfət Rauf Rafiq
    Ramil Ramin Rasim Rövşən Ruslan Rəna Reyhan Rübabə Ruhiyyə Səbinə Sevinc Sevda Sevil Səidə Səməd Sənan Samir Samirə
    Sahib Səadət Şəhla Şəbnəm Şahin Şahmar Şəfiqə Tural Turan Turqut Tofiq Tahir Təranə Tahirə Türkan Toğrul Tamerlan
    Ülvi Ülviyyə Ümid Vüsal Vüsalə Vaqif Vəfa Vüqar Yusif Yasin Yeganə Zaur Zakir Zəhra Zeynəb Zülfiyyə Zərifə Zamin
    """
    # tr
    """Ayşe Ahmet Ali Abdullah Adem Alper Arda Asuman Aslı Atilla Aylin Ayhan Aynur Banu Barış Başak Berk Berkay Beyza
    Burak Burcu Buse Bülent Cansu Can Cem Cemal Cemil Ceren Ceyda Cihan Deniz Derya Didem Dilek Doğan Doruk Ebru Ece Ecem
    Efe Elif Emine Emre Engin Enes Erdem Eren Erhan Erkan Erol Ersin Esra Eylül Fatih Fatma Ferhat Fırat Figen Filiz Furkan
    Gamze Gizem Gökhan Gökçe Gül Gülay Gülşen Gonca Hakan Halil Hande Hasan Hatice Haluk Harun Hülya Hüseyin İbrahim İlker
    İrem İsmail İpek Kaan Kadir Kemal Kerem Koray Kübra Levent Mehmet Melek Melike Melis Meltem Mert Merve Meryem Mesut
    Metin Murat Musa Mustafa Mustafa Nazlı Necla Nermin Neslihan Nihat Nilay Nilgün Nur Nuray Nurcan Oğuz Oğuzhan Okan Onur
    Orhan Osman Ozan Özge Özgür Özlem Pelin Pınar Polat Ramazan Recep Rana Seda Sedat Selim Selin Selma Semih Sena Serap
    Serdar Serhat Serkan Sevgi Sibel Sinan Songül Şule Şükrü Süleyman Tarık Tolga Tuba Tuğba Tuğçe Tülay Turgut Uğur Umut
    Ümit Ünal Veli Volkan Yağmur Yasemin Yasin Yavuz Yiğit Yusuf Zafer Zehra Zeki Zeynep Zeliha
    """
    # ru
    """Анна Анастасия Алина Алла Алёна Александра Алиса Ангелина Антонина Александр Алексей Андрей Антон Артём Артур
    Богдан Борис Вадим Валентин Валентина Валерий Валерия Варвара Василий Вера Вероника Виктор Виктория Виталий Владимир
    Владислав Вячеслав Галина Геннадий Георгий Глеб Григорий Даниил Дарья Денис Диана Дмитрий Евгений Евгения Егор
    Екатерина Елена Елизавета Жанна Захар Иван Игорь Илья Инна Ирина Кирилл Константин Кристина Ксения Лариса Лев Леонид
    Лидия Любовь Людмила Маргарита Марина Мария Марк Матвей Максим Михаил Надежда Наталья Наталия Никита Николай Нина
    Оксана Олег Олеся Ольга Павел Пётр Полина Раиса Роман Руслан Светлана Семён Сергей София Софья Станислав Степан
    Тамара Татьяна Тимофей Тимур Ульяна Фёдор Эдуард Юлия Юрий Яна Ярослав Саша Маша Даша Настя Катя Лена Таня Оля Наташа
    Аня Ваня Дима Миша Коля Серёжа Женя Юля Ира Света Паша Петя Вова Костя Гриша Никита
    """
)

# Names that are also ordinary words. They count only with a capital letter, and not alone at the start of a sentence.
AMBIGUOUS = _words(
    """can mark will may grace amber joy rose lily holly bill frank max dan sam ben tim rob pat art gene ann jack
    deniz doğan barış umut uğur gül melek yağmur derya sevgi eylül nur musa engin savaş zafer arzu aydan ayan nazlı
    dilek ipek çiçək lalə sevda ümid vəfa xanım ayan bahar polat metin veli isa eren irem onur cem ece efe emin
    вера надежда любовь лев роман марк света роза ира май joe roy leo mia ava ella ali aida emin tom banu sena rana
    turan novruz qurban ramazan christian jordan austin virginia madison mirzə kamal kamil hikmət əziz melis
    """
)

# Not part of a name: what stands before one, and words that are often capitalised.
NOT_NAME = _words(
    """
    salam sağ sağol sağolun hörmətli əziz ad adı adım adim soyad soyadı soyadım mənim menim mən men xanım bəy bey müəllim
    müəllimə həkim hekim doktor təşəkkür təşəkkürlər xahiş zəhmət olmasa sabahınız axşamınız günortanız xeyir hörmətlə
    sifariş sifarişim sifarişiniz qəbul qəbulunuz bağlama bağlamanı ünvan ünvanınız qiymət qiymətlər endirim çatdırılma
    bəli xeyr hələ indi bizim sizin necə neçə hara harada kim nə nə vaxt bazar şənbə cümə günü ay il və ilə üçün üçündür
    yazır deyir zəng edin
    merhaba selam selamlar sayın değerli benim ben hanım beyefendi hanımefendi hocam teşekkürler teşekkür günaydın iyi
    akşamlar günler geceler lütfen randevu randevunuz sipariş siparişim siparişiniz kargo kargoyu fatura fiyat fiyatlar
    adres adresiniz pazar pazartesi salı çarşamba perşembe cuma cumartesi günü evet hayır saygılarımla saygılar doktor
    hala henüz şimdi bizim sizin nasıl nerede ne kim hangi ve ile için yazıyor diyor arayın kartla ödeme indirim tekrar
    здравствуйте привет добрый добрая доброе вечер день утро уважаемый уважаемая меня зовут мое имя я это спасибо
    пожалуйста клиент врач доктор запись заказ доставка посылку посылка цены цена перезвоните пришлите фио и с на в для
    от уважением когда где как сколько можно есть мой моя вы мы он она не да нет пишет еще все жду хочу ищу очень рад
    hi hello hey dear thanks thank you mr mrs ms miss dr sir madam my name names is i i'm i am it its it's this that here
    speaking good morning afternoon evening best kind regards sincerely yours the a an and or but for from to with your our
    we he she they please call appointment order parcel booking price invoice yes no not very sorry looking waiting still
    just also so happy unhappy interested going trying having new old customer client team support sales manager if when
    where what who how why do does did are was were will would could should have has had want need going at on in of by as
    card kart iban email e-mail mail phone telefon telefonum nömrə nömrəm link müştəri müştərimiz
    bakı baku gəncə sumqayıt şəki lənkəran quba mingəçevir naxçıvan şirvan azərbaycan azerbaijan istanbul ankara izmir
    bursa antalya türkiyə türkiye turkey moskva tbilisi dubai london germany almaniya almanya москва москве россия
    sabah bu bugün bu gün dünən yarın dün today tomorrow yesterday monday tuesday wednesday thursday friday saturday sunday
    january february march april june july august september october november december
    istəyirəm axtarıram gözləyirəm razıyam gəlmişəm iptal etmek istiyorum arıyorum bekliyorum istemiyorum
    отменить оформить узнать согласен согласна готов готова
    """
)

# A name follows these in any case: "my name is john smith".
_AFTER_NAME_LABEL = (
    r"my (?:full )?name(?: is|'s|:)|(?:full |first |last )?name ?[:=]|called"
    r"|(?:menim |benim )?adim(?: soyadim)?|ad(?:i)?,? ?soyad(?:i)? ?[:=]|ad ?[:=]|soyad ?[:=]"
    r"|меня зовут|(?:мое )?имя(?: -|:)?|фио ?[:=]?|фамилия ?[:=]?"
)
# After these only a capitalised word, or a known first name, is a name: "I'm looking for..." is not.
_BEFORE_NAME = (
    r"i'm|i am|its|it's|this is|here is|dear|hi|hello|hey|thanks|thank you|mr\.?|mrs\.?|ms\.?|miss|dr\.?|doctor"
    r"|(?:best |kind |warm )?regards|sincerely|cheers"
    r"|men|bu|hormetli|eziz|salam|hekim|doktor|hormetle|tesekkurler|sag ?ol"
    r"|ben|sayin|merhaba|selam|saygilarimla|saygilar|sevgili"
    r"|я|это|уважаем(?:ый|ая)(?: клиент(?:ка)?)?|здравствуйте|привет|спасибо|врач|доктор|с уважением"
)
# After these, two capitalised words are a name: "call Winifred Oakes". It also hides some brands and places.
_BEFORE_FULL_NAME = r"call|contact|ask|meet|by|for|with|tell|patient|customer|client|mr|mrs"
_LABEL = re.compile(rf"(?<!\w)(?:{_AFTER_NAME_LABEL})[\s:,\-]*(?=\w)")
_BEFORE = re.compile(rf"(?<!\w)(?:{_BEFORE_NAME})[\s:,]*(?=\w)")
_FULL = re.compile(rf"(?<!\w)(?:{_BEFORE_FULL_NAME}) (?=\w)")

# Typical surname endings, on folded text.
_SURNAME = re.compile(
    r"\w{2,}(?:ova|yeva|eva|ov|yev|ev|zade|oglu|qizi|gil|li|lu|ovna|ovich|овна|ович|евич|евна"
    r"|ов|ова|ев|ева|ин|ина|ын|ына|ский|ская|цкий|цкая|енко|чук|их|ых|ой|ого|ову|еву|ину|ым|овым|евым)"
)
# Case endings that follow a name: Aysel-in, Mehmet-e, Ayşe'nin, Laura's.
_ENDING = re.compile(
    r"'?(?:s|n?in|n?un|y?[aeiu]|n?[dt][ae]n?|l[ae]|l[ae]r|dir|dur|cigim|cik|gil|а|у|ы|и|е|ой|ей|ом|ем|ю|я)"
)
_WORD = re.compile(r"\w+(?:['’]\w+)*")
_SENTENCE_START = re.compile(r"(?:^|[.!?\n])\s*$")


@dataclass(frozen=True)
class _Word:
    start: int
    end: int
    text: str
    folded: str

    @property
    def capital(self) -> bool:
        return self.text[:1].isupper()


def is_first_name(folded: str) -> bool:
    """A listed first name, also with a case ending ("ayselin", "mehmet'e", "анне")."""
    if folded in FIRST_NAMES:
        return True
    for size in range(len(folded) - 1, max(2, len(folded) - 6), -1):
        stem, ending = folded[:size], folded[size:]
        if not _ENDING.fullmatch(ending):
            continue
        if stem in FIRST_NAMES and (len(stem) >= 4 or ending.startswith("'")):
            return True
        # Russian names change their last letter: Анна -> Анне, Анны.
        if len(stem) >= 3 and (stem + "а" in FIRST_NAMES or stem + "я" in FIRST_NAMES):
            return True
    return False


def _base(folded: str) -> str:
    return folded.split("'")[0]


def is_not_name(folded: str) -> bool:
    return folded in NOT_NAME or _base(folded) in NOT_NAME or folded.isdigit() or "_" in folded


def words(text: str, start: int = 0, end: int | None = None) -> list[_Word]:
    folded = fold(text)
    return [_Word(m.start(), m.end(), m.group(), folded[m.start() : m.end()]) for m in _WORD.finditer(text, start, end if end is not None else len(text))]  # fmt: skip


def _adjacent(text: str, left: _Word, right: _Word) -> bool:
    """Only spaces between them, or the dot of an initial ("J. Smith")."""
    gap = text[left.end : right.start]
    return gap.strip(" ") == "" or (len(left.text) == 1 and gap.strip(" ") == ".")


def _alone_and_ambiguous(text: str, items: list[_Word]) -> bool:
    return (
        len(items) == 1
        and _base(items[0].folded) in AMBIGUOUS
        and _SENTENCE_START.search(text[: items[0].start]) is not None
    )


def _full_name_ends(text: str, items: list[_Word], index: int) -> bool:
    """The word at ``index`` follows a first name and is the last one of the phrase."""
    if index >= len(items) or is_not_name(items[index].folded) or not _adjacent(text, items[index - 1], items[index]):
        return False
    return (
        index + 1 == len(items)
        or not _adjacent(text, items[index], items[index + 1])
        or is_not_name(items[index + 1].folded)
    )


def grow(text: str, items: list[_Word], first: int, last: int) -> tuple[int, int]:
    """Adds the capitalised words next to a name, so no half of it stays: at most four words."""
    while last + 1 < len(items) and last - first < 3:
        following = items[last + 1]
        if not following.capital or is_not_name(following.folded) or not _adjacent(text, items[last], following):
            break
        last += 1
    while first > 0 and last - first < 3:
        before = items[first - 1]
        if not before.capital or is_not_name(before.folded) or not _adjacent(text, before, items[first]):
            break
        first -= 1
    return first, last


def find_names(text: str) -> list[tuple[int, int]]:
    items = words(text)
    if not items:
        return []
    by_start = {word.start: index for index, word in enumerate(items)}
    folded = fold(text)
    shouting = text.isupper()  # a capital letter says nothing here
    found: list[tuple[int, int]] = []

    def add(first: int, last: int) -> None:
        first, last = grow(text, items, first, last)
        if not _alone_and_ambiguous(text, items[first : last + 1]):
            found.append((items[first].start, items[last].end))

    # "my name is ...": up to three words, whatever their case.
    for match in _LABEL.finditer(folded):
        index = by_start.get(match.end())
        if index is None:
            continue
        last = index - 1
        while last + 1 < len(items) and last + 1 - index < 3:
            word = items[last + 1]
            if is_not_name(word.folded) or (last >= index and not _adjacent(text, items[last], word)):
                break
            if last >= index and items[index].capital and not word.capital:
                break
            last += 1
        if last >= index:
            add(index, last)

    # "I'm ...", "Hörmətli ...", a sign-off: a capitalised word.
    for match in _BEFORE.finditer(folded):
        index = by_start.get(match.end())
        if index is None or len(items[index].text) < 2 or is_not_name(items[index].folded):
            continue
        if items[index].capital and not shouting:
            add(index, index)
        # "i am john smith and ...": a listed first name, and the one word after it when nothing else follows.
        elif is_first_name(items[index].folded) and _full_name_ends(text, items, index + 1):
            found.append((items[index].start, items[index + 1].end))

    def capitalised_pair(index: int) -> bool:
        pair = items[index : index + 2]
        return (
            len(pair) == 2
            and all(word.capital and word.text.isalpha() and not is_not_name(word.folded) for word in pair)
            and _adjacent(text, *pair)
        )

    for match in _FULL.finditer(folded):
        index = by_start.get(match.end())
        if index is not None and capitalised_pair(index) and not shouting:
            add(index, index + 1)

    for index, word in enumerate(items):
        if is_not_name(word.folded):
            continue
        following = items[index + 1] if index + 1 < len(items) else None
        next_to = following is not None and _adjacent(text, word, following) and not is_not_name(following.folded)
        surname_next = next_to and _SURNAME.fullmatch(_base(following.folded)) is not None
        if is_first_name(word.folded):
            if word.capital:
                add(index, index)
            elif surname_next:
                add(index, index + 1)
            elif _base(word.folded) not in AMBIGUOUS and word.folded in FIRST_NAMES:
                add(index, index)
        # Two capitalised words, the second with a surname's ending.
        elif word.capital and surname_next and following.capital and not (shouting and len(items) > 3):
            add(index, index + 1)

    # The whole message, or a whole line, is two or three capitalised words: the answer to "What is your name?"
    for line in re.finditer(r"[^\n]+", text):
        inside = [index for index, word in enumerate(items) if line.start() <= word.start < line.end()]
        if len(inside) in (2, 3) and all(
            items[i].capital and items[i].text.isalpha() and not is_not_name(items[i].folded) for i in inside
        ):
            if all(_adjacent(text, items[a], items[b]) for a, b in zip(inside, inside[1:], strict=False)):
                found.append((items[inside[0]].start, items[inside[-1]].end))
    return found


def trim(text: str, start: int, end: int) -> tuple[int, int] | None:
    """The name inside what the model tagged, without greetings around it; None when nothing name-like is left."""
    items = words(text)
    inside = [index for index, word in enumerate(items) if word.start < end and start < word.end]
    while inside and (
        is_not_name(items[inside[0]].folded) or not items[inside[0]].capital or len(items[inside[0]].text) < 2
    ):
        inside.pop(0)
    # A name ends at the first word that can't be part of one ("Sabah gəlin" is not a name).
    for position, index in enumerate(inside):
        if not items[index].capital or is_not_name(items[index].folded):
            inside = inside[:position]
            break
    if not inside:
        return None
    first, last = grow(text, items, inside[0], inside[-1])
    if _alone_and_ambiguous(text, items[first : last + 1]):
        return None
    return items[first].start, items[last].end
