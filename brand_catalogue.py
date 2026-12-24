"""Validate a local, brand-owned product snapshot for the visual demo."""
import csv
import re
from decimal import Decimal, InvalidOperation


FIELDS = ('article_id', 'name', 'category', 'variant', 'season',
          'available_qty', 'price', 'currency')


def read_brand_catalogue(path, image_ids):
    """Return product records keyed by image ID; require a complete snapshot."""
    records = {}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(FIELDS):
            raise ValueError('Brand catalogue CSV needs exactly: ' + ', '.join(FIELDS))
        for line, row in enumerate(reader, 2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f'Malformed brand catalogue row {line}.')
            ident = row['article_id'].strip()
            if ident not in image_ids or ident in records:
                raise ValueError(f'Unknown or duplicate article ID on row {line}: {ident}')
            for field in ('name', 'category', 'variant', 'season'):
                row[field] = row[field].strip()
                if not row[field] or len(row[field]) > 160:
                    raise ValueError(f'Invalid {field} on row {line}.')
            qty = row['available_qty'].strip()
            if not re.fullmatch(r'0|[1-9][0-9]{0,8}', qty):
                raise ValueError(f'Invalid available_qty on row {line}.')
            try:
                price = Decimal(row['price'].strip())
            except InvalidOperation:
                raise ValueError(f'Invalid price on row {line}.') from None
            if (not price.is_finite() or price < 0 or price > 10_000_000
                    or price.as_tuple().exponent < -2):
                raise ValueError(f'Invalid price on row {line}.')
            currency = row['currency'].strip()
            if not re.fullmatch(r'[A-Z]{3}', currency):
                raise ValueError(f'Invalid currency on row {line}.')
            records[ident] = {'id': ident, 'name': row['name'],
                              'category': row['category'], 'variant': row['variant'],
                              'season': row['season'], 'available_qty': int(qty),
                              'price': f'{price:.2f}', 'currency': currency}
    if set(records) != set(image_ids):
        raise ValueError('Brand catalogue must have exactly one row per indexed image.')
    if not any(row['available_qty'] > 0 for row in records.values()):
        raise ValueError('Brand catalogue has no available products.')
    return records
