
import streamlit as st
import streamlit.components.v1 as components
import requests
import json
import re
from urllib.parse import quote
from collections import Counter
from functools import reduce
from math import gcd

from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors, rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D


# =========================================================
# 분자 탐험실
# Streamlit + PubChem + RDKit + 3Dmol.js
# =========================================================

st.set_page_config(
    page_title="분자 탐험실",
    page_icon="🧪",
    layout="wide"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Nanum+Gothic:wght@400;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Nanum Gothic', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #fffaf0, #f5f8ff);
}

.hero {
    padding: 1.5rem;
    border-radius: 22px;
    background: linear-gradient(110deg, #fff0c2, #e9f3ff);
    border: 1px solid #f1dfad;
}

.hero h1 {
    margin: 0;
    color: #24324a;
}

.hero p {
    margin-top: 0.5rem;
    color: #53627a;
}
</style>

<div class="hero">
<h1>🧪 분자 탐험실</h1>
<p>분자 이름이나 SMILES를 입력하고 구조와 물성을 탐험해 보세요.</p>
</div>
""", unsafe_allow_html=True)


PUBCHEM = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
PUG_VIEW = "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound"

HEADERS = {
    "User-Agent": "MoleculeExplorer/2.0 Educational App"
}


# ---------------------------------------------------------
# 1. 대표 물질 기본 정보
# ---------------------------------------------------------

KNOWN = {
    "물": ("water", 962, "O"),
    "water": ("water", 962, "O"),
    "h2o": ("water", 962, "O"),

    "에탄올": ("ethanol", 702, "CCO"),
    "ethanol": ("ethanol", 702, "CCO"),

    "포도당": (
        "D-glucose", 5793,
        "C(C1C(C(C(C(O1)O)O)O)O)O"
    ),
    "glucose": (
        "D-glucose", 5793,
        "C(C1C(C(C(C(O1)O)O)O)O)O"
    ),

    "아세트산": ("acetic acid", 176, "CC(=O)O"),
    "acetic acid": ("acetic acid", 176, "CC(=O)O"),

    "아세톤": ("acetone", 180, "CC(=O)C"),
    "acetone": ("acetone", 180, "CC(=O)C"),

    "벤젠": ("benzene", 241, "c1ccccc1"),
    "benzene": ("benzene", 241, "c1ccccc1"),

    "카페인": (
        "caffeine", 2519,
        "Cn1c(=O)c2c(ncn2C)n(C)c1=O"
    ),
    "caffeine": (
        "caffeine", 2519,
        "Cn1c(=O)c2c(ncn2C)n(C)c1=O"
    ),

    "아스피린": (
        "aspirin", 2244,
        "CC(=O)Oc1ccccc1C(=O)O"
    ),
    "aspirin": (
        "aspirin", 2244,
        "CC(=O)Oc1ccccc1C(=O)O"
    )
}


# ---------------------------------------------------------
# 2. PubChem 데이터 가져오기
# ---------------------------------------------------------

@st.cache_data(ttl=3600, show_spinner=False)
def get_json(url):

    response = requests.get(
        url,
        headers=HEADERS,
        timeout=20
    )

    response.raise_for_status()

    return response.json()


def search_cid(query):

    url = (
        f"{PUBCHEM}/compound/name/"
        f"{quote(query, safe='')}/cids/JSON"
    )

    try:

        result = get_json(url)

        ids = result.get(
            "IdentifierList", {}
        ).get("CID", [])

        if ids:
            return int(ids[0])

    except (
        requests.RequestException,
        ValueError,
        KeyError,
        TypeError
    ):
        pass

    # SMILES로도 검색 시도

    url = (
        f"{PUBCHEM}/compound/smiles/"
        f"{quote(query, safe='')}/cids/JSON"
    )

    result = get_json(url)

    ids = result.get(
        "IdentifierList", {}
    ).get("CID", [])

    if not ids:
        raise ValueError(
            "검색 결과가 없습니다. "
            "물질 이름 또는 SMILES를 확인해 주세요."
        )

    return int(ids[0])


@st.cache_data(ttl=3600, show_spinner=False)
def get_properties(cid):

    fields = (
        "Title,IUPACName,MolecularFormula,"
        "MolecularWeight,CanonicalSMILES,"
        "IsomericSMILES,InChI"
    )

    url = (
        f"{PUBCHEM}/compound/cid/{cid}/property/"
        f"{fields}/JSON"
    )

    result = get_json(url)

    rows = result.get(
        "PropertyTable", {}
    ).get("Properties", [])

    if rows and isinstance(rows[0], dict):
        return rows[0]

    return {}


def resolve_molecule(query):

    key = query.strip().lower()

    if key in KNOWN:

        name, cid, fallback_smiles = KNOWN[key]

        try:
            props = get_properties(cid)
        except Exception:
            props = {}

        smiles = (
            props.get("IsomericSMILES")
            or props.get("CanonicalSMILES")
            or fallback_smiles
        )

        title = props.get("Title") or name

        return cid, props, smiles, title

    cid = search_cid(query.strip())

    props = get_properties(cid)

    smiles = (
        props.get("IsomericSMILES")
        or props.get("CanonicalSMILES")
    )

    if not isinstance(smiles, str) or not smiles.strip():

        raise ValueError(
            "PubChem에 이 물질의 SMILES 구조 정보가 없습니다."
        )

    title = props.get("Title") or query

    return cid, props, smiles, title


# ---------------------------------------------------------
# 3. RDKit 분자 구조 계산
# ---------------------------------------------------------

def make_molecule(smiles):

    if not isinstance(smiles, str) or not smiles.strip():

        raise ValueError(
            "분자 구조(SMILES)가 비어 있습니다."
        )

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:

        raise ValueError(
            "RDKit이 분자 구조를 해석하지 못했습니다."
        )

    return mol


def draw_svg(mol, legend=""):

    molecule = Chem.Mol(mol)

    rdDepictor.Compute2DCoords(molecule)

    drawer = rdMolDraw2D.MolDraw2DSVG(
        760, 440
    )

    drawer.drawOptions().addStereoAnnotation = True
    drawer.drawOptions().bondLineWidth = 2

    drawer.DrawMolecule(
        molecule,
        legend=legend
    )

    drawer.FinishDrawing()

    return drawer.GetDrawingText()


# ---------------------------------------------------------
# 4. 실험식 계산
# ---------------------------------------------------------

def calculate_empirical_formula(mol):

    molecule = Chem.AddHs(
        Chem.RemoveHs(mol)
    )

    counts = Counter(
        atom.GetSymbol()
        for atom in molecule.GetAtoms()
    )

    if not counts:
        return "자료 없음"

    divisor = reduce(
        gcd,
        counts.values()
    )

    order = []

    if "C" in counts:
        order.append("C")

    if "H" in counts:
        order.append("H")

    order += sorted(
        element
        for element in counts
        if element not in ("C", "H")
    )

    result = ""

    for element in order:

        number = counts[element] // divisor

        result += element

        if number != 1:
            result += str(number)

    return result


# ---------------------------------------------------------
# 5. 시성식
# ---------------------------------------------------------

CONDENSED_FORMULAS = {

    962: "H₂O",

    702: "CH₃CH₂OH",

    176: "CH₃COOH",

    180: "CH₃COCH₃",

    241: "C₆H₆ (고리 구조)",

    2244: "CH₃COOC₆H₄COOH",

    5793: "포도당의 고리형 구조 참고",

    2519: "카페인의 축약 구조는 구조식 참고"
}


# ---------------------------------------------------------
# 6. PubChem 물성 정보
# ---------------------------------------------------------

def walk_sections(obj):

    if isinstance(obj, dict):

        heading = obj.get(
            "TOCHeading", ""
        )

        for info in obj.get("Information", []) or []:

            if not isinstance(info, dict):
                continue

            value = info.get("Value", {})

            texts = []

            if isinstance(value, dict):

                for item in value.get(
                    "StringWithMarkup", []
                ):

                    if (
                        isinstance(item, dict)
                        and item.get("String")
                    ):

                        texts.append(item["String"])

                for item in value.get("Number", []):

                    if (
                        isinstance(item, dict)
                        and item.get("Number") is not None
                    ):

                        number = str(item["Number"])

                        unit = item.get("Unit")

                        if unit:
                            number += f" {unit}"

                        texts.append(number)

            elif isinstance(value, str):

                texts.append(value)

            if texts:

                yield heading, " / ".join(texts)

        for child in obj.get("Section", []) or []:

            yield from walk_sections(child)

    elif isinstance(obj, list):

        for child in obj:

            yield from walk_sections(child)


@st.cache_data(ttl=3600, show_spinner=False)
def get_physical_data(cid):

    try:

        url = f"{PUG_VIEW}/{cid}/JSON"

        data = get_json(url)

        sections = data.get(
            "Record", {}
        ).get("Section", [])

        return list(
            walk_sections(sections)
        )

    except Exception:

        return []


def find_property(sections, keywords):

    for heading, value in sections:

        if any(
            word in heading.lower()
            for word in keywords
        ):

            if value.strip():

                return re.sub(
                    r"\s+",
                    " ",
                    value
                ).strip()

    return "없음"


# ---------------------------------------------------------
# 7. 3D 구조
# ---------------------------------------------------------

def get_3d_sdf(cid):

    url = (
        f"{PUBCHEM}/compound/cid/{cid}/SDF"
        "?record_type=3d"
    )

    response = requests.get(
        url,
        headers=HEADERS,
        timeout=25
    )

    response.raise_for_status()

    sdf = response.text

    if (
        "V2000" not in sdf
        and "V3000" not in sdf
    ):

        raise ValueError(
            "3D 좌표가 제공되지 않습니다."
        )

    return sdf


def show_3d(sdf, spacefill=False):

    raw = json.dumps(sdf)

    if spacefill:

        style = "{sphere:{scale:0.34}}"

    else:

        style = (
            "{stick:{radius:0.16},"
            "sphere:{scale:0.25}}"
        )

    html = f"""
    <div id="mol3d"
         style="width:100%;height:440px;
         background:#fbfdff;border-radius:14px;">
    </div>

    <script src="https://3Dmol.org/build/3Dmol-min.js"></script>

    <script>

    const data = {raw};

    const viewer = $3Dmol.createViewer(
        document.getElementById("mol3d"),
        {{backgroundColor:"#fbfdff"}}
    );

    viewer.addModel(data, "sdf");

    viewer.setStyle(
        {{}},
        {style}
    );

    viewer.zoomTo();
    viewer.render();
    viewer.spin(true);

    </script>
    """

    components.html(
        html,
        height=455,
        scrolling=False
    )


# ---------------------------------------------------------
# 8. 사용자 입력
# ---------------------------------------------------------

st.subheader("🔎 어떤 분자를 알아볼까요?")

with st.form("search_form"):

    query = st.text_input(
        "분자 이름 또는 SMILES",
        value="water",
        placeholder=(
            "예: water, 물, ethanol, "
            "에탄올, glucose, benzene, CCO"
        )
    )

    submitted = st.form_submit_button(
        "분자 구조 찾기",
        type="primary",
        use_container_width=True
    )


if "current_query" not in st.session_state:

    st.session_state.current_query = "water"


if submitted:

    st.session_state.current_query = query.strip()


query = st.session_state.current_query


# ---------------------------------------------------------
# 9. 분자 검색 및 화면 출력
# ---------------------------------------------------------

if query:

    try:

        with st.spinner(
            "분자 정보를 검색하고 구조를 계산하고 있습니다..."
        ):

            cid, props, smiles, title = resolve_molecule(query)

            mol = make_molecule(smiles)

            sections = get_physical_data(cid)

        formula = (
            props.get("MolecularFormula")
            or rdMolDescriptors.CalcMolFormula(mol)
        )

        iupac = (
            props.get("IUPACName")
            or "자료 없음"
        )

        mass = Descriptors.MolWt(mol)

        empirical = calculate_empirical_formula(mol)

        st.divider()

        st.header(f"🧬 {title}")

        st.caption(
            f"검색어: {query} | PubChem CID: {cid}"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric("분자식", formula)

        col2.metric(
            "화학식량",
            f"{mass:.3f} g/mol"
        )

        col3.metric(
            "원자 수",
            str(Chem.AddHs(mol).GetNumAtoms())
        )

        # ---------------------------------------------
        # 구조 탭
        # ---------------------------------------------

        st.subheader("분자 구조")

        tabs = st.tabs([
            "루이스 구조식",
            "공-막대 모형",
            "공간 채움 모형",
            "골격 구조식",
            "회전 가능한 3D"
        ])

        with tabs[0]:

            st.info(
                "2D 결합 구조를 표시합니다. "
                "모든 비공유 전자쌍을 점으로 배치한 "
                "전용 루이스 전자점 표기와는 다를 수 있습니다."
            )

            components.html(
                draw_svg(mol, "2D 결합 구조"),
                height=455
            )

        with tabs[1]:

            try:

                sdf = get_3d_sdf(cid)

                show_3d(sdf)

            except Exception:

                st.warning(
                    "3D 좌표를 가져오지 못했습니다. "
                    "2D 구조를 대신 표시합니다."
                )

                components.html(
                    draw_svg(mol),
                    height=455
                )

        with tabs[2]:

            try:

                sdf = get_3d_sdf(cid)

                show_3d(
                    sdf,
                    spacefill=True
                )

            except Exception:

                st.warning(
                    "공간 채움 모형용 3D 좌표가 제공되지 않습니다."
                )

        with tabs[3]:

            if any(
                atom.GetSymbol() == "C"
                for atom in mol.GetAtoms()
            ):

                st.caption(
                    "탄소 골격 중심의 구조입니다. "
                    "RDKit 그림은 전문 골격식의 "
                    "모든 생략 규칙을 완벽히 적용하지 않을 수 있습니다."
                )

                components.html(
                    draw_svg(mol, "골격 구조"),
                    height=455
                )

            else:

                st.info(
                    "탄소를 포함하지 않아 "
                    "골격 구조식이 적용되지 않습니다."
                )

        with tabs[4]:

            try:

                st.caption(
                    "마우스로 드래그해 회전하고 "
                    "휠로 확대·축소할 수 있습니다."
                )

                sdf = get_3d_sdf(cid)

                show_3d(sdf)

            except Exception:

                st.warning(
                    "이 물질의 회전 가능한 3D 좌표를 "
                    "PubChem에서 제공하지 않습니다."
                )

        # ---------------------------------------------
        # 물성 정보
        # ---------------------------------------------

        melting = find_property(
            sections,
            ["melting point"]
        )

        boiling = find_property(
            sections,
            ["boiling point"]
        )

        density = find_property(
            sections,
            ["density"]
        )

        flash = find_property(
            sections,
            ["flash point"]
        )

        st.divider()

        st.subheader("📋 분자 정보")

        rows = [

            ("분자식", formula),

            (
                "시성식",
                CONDENSED_FORMULAS.get(
                    cid,
                    "자료 없음 (물질별 확인 필요)"
                )
            ),

            ("실험식", empirical),

            (
                "화학식량",
                f"{mass:.3f} g/mol (RDKit 계산값)"
            ),

            ("녹는점", melting),

            ("끓는점", boiling),

            ("밀도 (25°C)", density),

            ("인화점", flash)

        ]

        st.dataframe(
            [
                {"항목": key, "값": value}
                for key, value in rows
            ],
            hide_index=True,
            use_container_width=True
        )

        st.subheader("참고 정보")

        st.markdown(f"""
- **IUPAC 명칭:** {iupac}
- **SMILES:** `{smiles}`
- **데이터 출처:** [PubChem 물질 페이지](https://pubchem.ncbi.nlm.nih.gov/compound/{cid})
- 물성값은 등록된 원자료이며 측정 조건에 따라 차이가 있을 수 있습니다.
""")

        st.caption(
            "물성 데이터가 없는 경우 '없음'으로 표시됩니다. "
            "밀도 측정 온도가 25°C인지 원자료를 확인하세요."
        )

    except requests.Timeout:

        st.error(
            "PubChem 응답 시간이 초과되었습니다. "
            "잠시 후 다시 시도해 주세요."
        )

    except requests.HTTPError as error:

        st.error(
            f"PubChem 서버 요청 오류: {error}"
        )

        st.info(
            "물, water, 에탄올, ethanol, "
            "포도당, benzene 등으로 다시 검색해 보세요."
        )

    except requests.RequestException:

        st.error(
            "인터넷 연결 또는 PubChem 서버 연결에 실패했습니다."
        )

    except (
        ValueError,
        TypeError,
        KeyError
    ) as error:

        st.error(
            f"분자 정보를 처리할 수 없습니다: {error}"
        )

        st.info(
            "예시: water, 물, ethanol, glucose, benzene"
        )

    except Exception as error:

        st.error(
            f"예상하지 못한 오류: {error}"
        )


# ---------------------------------------------------------
# 10. 하단 안내
# ---------------------------------------------------------

st.divider()

st.caption(
    "교육용 참고 도구입니다. PubChem·RDKit·3Dmol.js를 "
    "사용하므로 인터넷 연결이 필요하며, 분자별로 "
    "3D 좌표와 물성 데이터 제공 여부가 다릅니다."
)
