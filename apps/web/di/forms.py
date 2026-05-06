from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from django import forms


PROVIDER_CHOICES = [
    ("yfinance", "yfinance (Yahoo)"),
    ("stooq", "stooq"),
    ("local_csv", "local_csv (data/import/SYMBOL.csv)"),
    ("csv_upload", "CSV upload"),
]


class IngestForm(forms.Form):
    provider = forms.ChoiceField(choices=PROVIDER_CHOICES, initial="yfinance")
    symbols = forms.CharField(required=False, initial="AAPL,MSFT", help_text='Comma separated, e.g. "AAPL,MSFT"')
    start = forms.DateField(required=True, initial=date(2015, 1, 1), widget=forms.DateInput(attrs={"type": "date"}))
    end = forms.DateField(required=True, initial=date.today, widget=forms.DateInput(attrs={"type": "date"}))
    csv_file = forms.FileField(required=False)
    upload_symbol = forms.CharField(required=False, initial="AAPL", help_text="Used if CSV has no symbol column")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Bootstrap-friendly classes
        for name, field in self.fields.items():
            if isinstance(field.widget, forms.Select):
                field.widget.attrs.setdefault("class", "form-select")
            elif isinstance(field.widget, forms.FileInput):
                field.widget.attrs.setdefault("class", "form-control")
            else:
                field.widget.attrs.setdefault("class", "form-control")

    def clean(self):
        cleaned = super().clean()
        provider = cleaned.get("provider")
        if provider == "csv_upload":
            if not cleaned.get("csv_file"):
                self.add_error("csv_file", "CSV file is required for csv_upload provider.")
        else:
            if not (cleaned.get("symbols") or "").strip():
                self.add_error("symbols", "Symbols are required for this provider.")
        return cleaned

