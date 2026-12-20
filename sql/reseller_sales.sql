-- B2B order lines (resellers). Ship and due dates are left out: every order ships 7 days after it is placed
-- (all but 9 reseller lines), so they carry no information.
SELECT
    f.SalesOrderNumber,
    f.SalesOrderLineNumber,
    CAST(f.OrderDate AS date)                         AS OrderDate,
    f.ResellerKey,
    f.EmployeeKey,
    f.ProductKey,
    f.PromotionKey,
    f.SalesTerritoryKey,
    f.CurrencyKey,
    f.OrderQuantity,
    CAST(f.UnitPrice AS decimal(19, 4))               AS UnitPrice,
    CAST(f.UnitPriceDiscountPct AS decimal(9, 4))     AS UnitPriceDiscountPct,
    CAST(f.DiscountAmount AS decimal(19, 4))          AS DiscountAmount,
    CAST(f.ProductStandardCost AS decimal(19, 4))     AS ProductStandardCost,
    CAST(f.TotalProductCost AS decimal(19, 4))        AS TotalProductCost,
    CAST(f.SalesAmount AS decimal(19, 4))             AS SalesAmount
FROM dbo.FactResellerSales AS f
ORDER BY f.SalesOrderNumber, f.SalesOrderLineNumber;
