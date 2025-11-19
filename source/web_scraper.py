from bs4 import BeautifulSoup
from urllib.request import urlopen, Request
from urllib.parse import urlparse
import re
from pathlib import Path


#########################
# 1. Define functions
#########################
class WebScraper:

    def __init__(
        self,
        data_path="./data",
    ):
        self.data_path = Path(data_path)
        self.data_path.mkdir(parents=True, exist_ok=True)

    def extract_text(self, url: str) -> str:
        """
        Extracts ALL text from a URL.
        """
        req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
        html = urlopen(req).read()
        soup = BeautifulSoup(html, "html.parser")
        text = soup.get_text()
        cleaned_text = " ".join(text.split()).strip(" \t")  # keep spaces!

        return cleaned_text

    def _make_filename(self, org_name: str) -> str:
        num = 0
        while True:
            filename = self.data_path / f"{org_name}_{num}_guidelines.txt"
            if not filename.exists():
                return filename
            num += 1

    def save_text_file(self, url: str, text: str, to_grep: list[str]) -> Path:
        """
        Saves the extracted text to a .txt file in your local directory.
        """

        organization_name = urlparse(url).netloc
        for string in to_grep:
            organization_name = organization_name.replace(string, "")
        organization_name = organization_name.replace(".", "_")

        file_path = self._make_filename(organization_name)

        with open(file_path, "w", encoding="utf-8") as file:
            file.write(text)

        return file_path
