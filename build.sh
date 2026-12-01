#!/bin/bash
# Rebuild index.html from page.html.
cd "$(dirname "$0")"
{ printf '<!doctype html>\n<html lang="en">\n<meta charset="utf-8">\n<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'; cat page.html; printf '</html>\n'; } > index.html
