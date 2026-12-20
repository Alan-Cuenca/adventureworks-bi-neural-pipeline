-- B2C customers. Names, e-mail, phone and address are left out on purpose: the people are
-- fictional, but the pipeline does not need personal data and should not carry it.
-- DateFirstPurchase is kept for reference only: features must recompute it before each cutoff.
SELECT
    c.CustomerKey,
    c.BirthDate,
    c.Gender,
    c.MaritalStatus,
    CAST(c.YearlyIncome AS decimal(19, 4))    AS YearlyIncome,
    c.TotalChildren,
    c.NumberChildrenAtHome,
    c.EnglishEducation                        AS Education,
    c.EnglishOccupation                       AS Occupation,
    c.HouseOwnerFlag,
    c.NumberCarsOwned,
    c.CommuteDistance,
    c.DateFirstPurchase,
    g.EnglishCountryRegionName                AS Country,
    g.StateProvinceCode,
    g.SalesTerritoryKey
FROM dbo.DimCustomer AS c
JOIN dbo.DimGeography AS g ON g.GeographyKey = c.GeographyKey
ORDER BY c.CustomerKey;
