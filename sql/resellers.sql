-- B2B resellers. Name, phone, address and bank are left out. FirstOrderYear, LastOrderYear and
-- OrderMonth are left out too: they summarise the whole order history, so they would leak the
-- future into any model trained at an earlier cutoff.
SELECT
    r.ResellerKey,
    r.BusinessType,
    r.NumberEmployees,
    r.OrderFrequency,
    r.ProductLine,
    CAST(r.AnnualSales AS decimal(19, 4))     AS AnnualSales,
    CAST(r.AnnualRevenue AS decimal(19, 4))   AS AnnualRevenue,
    r.YearOpened,
    g.EnglishCountryRegionName                AS Country,
    g.StateProvinceCode,
    g.SalesTerritoryKey
FROM dbo.DimReseller AS r
JOIN dbo.DimGeography AS g ON g.GeographyKey = r.GeographyKey
ORDER BY r.ResellerKey;
