from bs4 import BeautifulSoup
from urllib.request import urlopen, Request
from urllib.parse import urlparse
import re
from pathlib import Path

#########################
# 1. Define functions
#########################
def extract_text(url: str) -> str:
    """
    Extracts ALL text from a URL.
    """
    req = Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    html = urlopen(req).read()
    soup = BeautifulSoup(html, 'html.parser')
    text = soup.get_text()
    cleaned_text = ' '.join(text.split()).strip(' \t') # keep spaces!

    return cleaned_text

def save_text_file(url: str, text: str, to_grep: list[str]) -> None:
    """
    Saves the extracted text to a .txt file in your local directory.
    """
    def _make_filename(org_name: str) -> str:
        num = 0
        filename = f"{org_name}_{num}_guidelines.txt"
        while Path(filename).is_file():
            num = num + 1
            filename = f"{org_name}_{num}_guidelines.txt"
        return filename

    organization_name = urlparse(url).netloc
    for string in to_grep:
        organization_name = organization_name.replace(string, "")
    organization_name = organization_name.replace(".", "_")

    file_name = _make_filename(organization_name)

    with open(f"../Data/{file_name}", "w", encoding="utf-8") as file:
        file.write(text)


#########################
# 2. Scrape from select sources
#########################
url_list = [
    "https://www.idsociety.org/practice-guideline/covid-19-guideline-treatment-and-management/",
    "https://www.nice.org.uk/guidance/ng191/chapter/4-Therapeutics-for-COVID-19",
    "https://www.cdc.gov/covid/treatment/index.html",
    "https://archive.cdc.gov/www_cdc_gov/coronavirus/2019-ncov/your-health/treatments-for-severe-illness.html",
    "https://www.ncbi.nlm.nih.gov/books/NBK571450/",
    "https://www.cdc.gov/covid/hcp/clinical-care/outpatient-treatment.html"
]

grep_words = [
    "www.",
    ".org",
    ".gov",
    ".uk",
    "archive.",
]

for url in url_list:
    save_text_file(url, extract_text(url), grep_words)