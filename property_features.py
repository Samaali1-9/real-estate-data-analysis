import numpy as np
import pandas as pd

RAW_FEATURES = ['area_sqm','bedrooms','bathrooms','amenities_count','city','town','district','subdistrict','property_type','completion_status','furnished','payment_method']
AREA_LABELS = ['Small','Medium','Large','Very Large']

def build_features(X):
    # Keep predictors only.
    d = X.loc[:, RAW_FEATURES].copy()
    for col in ['area_sqm','bedrooms','bathrooms','amenities_count']:
        d[col] = pd.to_numeric(d[col],errors='coerce')
    # Fixed area bands; missing area remains a separate category.
    d['area_category'] = pd.cut(d.area_sqm,[0,100,200,350,np.inf],labels=AREA_LABELS).astype(object).fillna('unknown')
    # Sum of bedrooms and bathrooms, not every room.
    d['total_rooms'] = d.bedrooms + d.bathrooms
    # Avoid dividing by zero for studios.
    den = d.bedrooms.where(d.bedrooms>0)
    d['area_per_bedroom'] = d.area_sqm / den
    d['bathroom_bedroom_ratio'] = d.bathrooms / den
    d['is_studio'] = (d.bedrooms==0).astype(int)
    return d
