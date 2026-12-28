"""Approve the official GES DISC Earthdata Cloud application in memory.

Credentials and cookies are held only by this process.  The script prints a
sanitized description of the approval form and requires the literal word
APPROVE before submitting it.
"""

from __future__ import annotations

import getpass
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup


APPROVAL_URL = (
    "https://urs.earthdata.nasa.gov/approve_app"
    "?client_id=e2WVk8Pw6weeLUKZYOxvTQ"
)
URS_ORIGIN = "https://urs.earthdata.nasa.gov"


def form_payload(form, *, include_submit: bool = True) -> dict[str, str]:
    payload: dict[str, str] = {}
    for field in form.find_all(["input", "button"]):
        name = field.get("name")
        field_type = (field.get("type") or "").lower()
        if not name or field_type in {"password", "text"}:
            continue
        if field_type in {"submit", "button"} and not include_submit:
            continue
        if field_type == "checkbox" and not field.has_attr("checked"):
            continue
        payload[name] = field.get("value") or field.get_text(" ", strip=True)
    return payload


def main() -> int:
    username = input("Earthdata username: ")
    password = getpass.getpass("Earthdata password: ")
    with requests.Session() as session:
        first = session.get(APPROVAL_URL, timeout=30)
        first.raise_for_status()
        page = BeautifulSoup(first.text, "html.parser")
        login_form = page.find("form", action="/login")
        if login_form is None:
            raise RuntimeError("Earthdata login form was not found")
        payload = form_payload(login_form)
        payload.update(username=username, password=password, commit="Log in")
        signed_in = session.post(
            urljoin(URS_ORIGIN, login_form.get("action")),
            data=payload,
            timeout=30,
        )
        signed_in.raise_for_status()
        page = BeautifulSoup(signed_in.text, "html.parser")
        text = page.get_text(" ", strip=True)
        title = page.title.get_text(" ", strip=True) if page.title else ""
        print(f"SIGNED_IN_URL={signed_in.url}")
        print(f"PAGE_TITLE={title}")
        print(f"PAGE_TEXT={text[:1000]}")

        forms = [form for form in page.find_all("form") if form.get("action")]
        approval_form = next(
            (
                form
                for form in forms
                if any(
                    word in form.get_text(" ", strip=True).lower()
                    for word in ("approve", "authorize", "allow")
                )
                or "approve" in (form.get("action") or "").lower()
            ),
            forms[0] if forms else None,
        )
        if approval_form is None:
            if "already" in text.lower() and "approved" in text.lower():
                print("RESULT=ALREADY_APPROVED")
                return 0
            raise RuntimeError("Earthdata application approval form was not found")

        fields = [
            (field.get("name"), field.get("type"), field.get("value"))
            for field in approval_form.find_all(["input", "button"])
            if field.get("type") != "password"
        ]
        print(f"APPROVAL_ACTION={approval_form.get('action')}")
        print(f"APPROVAL_FIELDS={fields}")
        if input("Type APPROVE to grant GES DISC access: ").strip() != "APPROVE":
            print("RESULT=CANCELLED")
            return 2

        approval = session.request(
            (approval_form.get("method") or "post").upper(),
            urljoin(URS_ORIGIN, approval_form.get("action")),
            data=form_payload(approval_form),
            timeout=30,
        )
        approval.raise_for_status()
        result_text = BeautifulSoup(approval.text, "html.parser").get_text(
            " ", strip=True
        )
        print(f"RESULT_URL={approval.url}")
        print(f"RESULT_TEXT={result_text[:1000]}")
        print("RESULT=SUBMITTED")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
