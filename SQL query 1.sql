CREATE OR ALTER VIEW [dbo].[dim_smoking_status] AS
SELECT DISTINCT
    CASE
        WHEN smoking_status = 'never smoked' THEN 1
        WHEN smoking_status = 'smokes' THEN 2
        WHEN smoking_status = 'formerly smoked' THEN 3
        WHEN smoking_status = 'Unknown' THEN 4
        ELSE 5
    END AS smoking_status_key,
    smoking_status
FROM [dbo].[healthcare-dataset-stroke-data];