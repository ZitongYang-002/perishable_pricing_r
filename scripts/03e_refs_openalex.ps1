$ErrorActionPreference = "Continue"
$dois = @(
  "10.1287/mnsc.40.8.999",
  "10.1287/mnsc.43.1.64",
  "10.1287/mnsc.49.10.1287.17315",
  "10.1287/opre.1040.0127",
  "10.1038/nature14236"
)
$filter = ($dois | ForEach-Object { "doi:$_" }) -join "|"
$url = "https://api.openalex.org/works?filter=$filter&per-page=10&select=doi,title,publication_year,biblio,primary_location"
try {
  $r = Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 45 -Headers @{"User-Agent"="research-agent/1.0 (mailto:research@example.org)"}
  $obj = $r.Content | ConvertFrom-Json
  $out = @()
  foreach ($w in $obj.results) {
    $rec = [pscustomobject]@{
      doi = $w.doi
      title = $w.title
      year = $w.publication_year
      journal = $w.primary_location.source.display_name
      volume = $w.biblio.volume
      issue = $w.biblio.issue
      first_page = $w.biblio.first_page
      last_page = $w.biblio.last_page
    }
    $out += $rec
    Write-Output ("{0} | {1} {2}({3}): {4}-{5} | {6}" -f $rec.year, $rec.journal, $rec.volume, $rec.issue, $rec.first_page, $rec.last_page, $rec.doi)
  }
  $out | ConvertTo-Json -Depth 4 | Out-File -FilePath "perishable_pricing/data/processed/refs_openalex.json" -Encoding utf8
} catch {
  Write-Output "FAIL -> $($_.Exception.Message)"
}
