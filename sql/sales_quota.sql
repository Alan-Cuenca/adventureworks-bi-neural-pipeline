-- Quarterly sales quota per salesperson (163 rows): too few for a neural network, kept for the
-- BI dashboard. Employee names and personal fields are left out.
SELECT
    q.EmployeeKey,
    e.SalesTerritoryKey,
    q.CalendarYear,
    q.CalendarQuarter,
    CAST(q.SalesAmountQuota AS decimal(19, 4)) AS SalesAmountQuota
FROM dbo.FactSalesQuota AS q
JOIN dbo.DimEmployee AS e ON e.EmployeeKey = q.EmployeeKey
ORDER BY q.EmployeeKey, q.CalendarYear, q.CalendarQuarter;
