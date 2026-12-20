-- One row per product version (a product code can have several versions over time).
-- Weight is converted to kilograms: the warehouse mixes grams (G) and pounds (LB).
SELECT
    p.ProductKey,
    p.ProductAlternateKey                     AS ProductCode,
    p.EnglishProductName                      AS ProductName,
    s.EnglishProductSubcategoryName           AS Subcategory,
    c.EnglishProductCategoryName              AS Category,
    p.ModelName,
    p.Color,
    p.Size,
    CAST(CASE p.WeightUnitMeasureCode
             WHEN 'G'  THEN p.Weight / 1000.0
             WHEN 'LB' THEN p.Weight * 0.45359237
         END AS decimal(10, 4))               AS WeightKg,
    CAST(p.StandardCost AS decimal(19, 4))    AS StandardCost,
    CAST(p.ListPrice AS decimal(19, 4))       AS ListPrice,
    CAST(p.DealerPrice AS decimal(19, 4))     AS DealerPrice,
    p.FinishedGoodsFlag,
    p.SafetyStockLevel,
    p.ReorderPoint,
    p.DaysToManufacture,
    p.ProductLine,
    p.Class,
    p.Style,
    CAST(p.StartDate AS date)                 AS StartDate,
    CAST(p.EndDate AS date)                   AS EndDate
FROM dbo.DimProduct AS p
LEFT JOIN dbo.DimProductSubcategory AS s ON s.ProductSubcategoryKey = p.ProductSubcategoryKey
LEFT JOIN dbo.DimProductCategory AS c ON c.ProductCategoryKey = s.ProductCategoryKey
ORDER BY p.ProductKey;
